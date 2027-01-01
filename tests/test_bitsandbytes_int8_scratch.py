# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound BitsAndBytes INT8 activation and epilogue FP32 scratch.

The pre-fix ``BitsAndBytesLinear`` INT8 forward for a BF16/FP32 activation
materialized several full-width FP32 activation and epilogue tensors. The
bounded path keeps at most one row chunk of that scratch while every value
stays bitwise identical to the unchunked expression.
"""

from __future__ import annotations

import sys

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.bitsandbytes import (
    BITSANDBYTES_AVAILABLE,
    BitsAndBytesLinear,
    _int8_vectorwise_quant_fp32,
)


pytestmark = [
    pytest.mark.skipif(not BITSANDBYTES_AVAILABLE, reason="bitsandbytes backend unavailable"),
]


def _prefill_kernel(dtype: torch.dtype, *, in_features: int, out_features: int) -> BitsAndBytesLinear:
    torch.manual_seed(2048)
    linear = nn.Linear(in_features, out_features, bias=True).to(dtype).eval()
    kernel = BitsAndBytesLinear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        dtype=dtype,
    ).eval()
    kernel.pack_original(linear=linear, scales=None, zeros=None)
    kernel.post_init()
    return kernel


def _measured_forward_peak(kernel: BitsAndBytesLinear, x: torch.Tensor) -> tuple[torch.Tensor, int]:
    with torch.inference_mode():
        kernel(x)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        out = kernel(x)
    torch.cuda.synchronize()
    return out, torch.cuda.max_memory_allocated() - baseline


def _a8w8_row_oracle(kernel: BitsAndBytesLinear, x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Independent FP64 A8W8 oracle over the selected activation rows."""

    weight64 = kernel.weight.to(torch.float64) * (kernel.weight_scb.to(torch.float64) / 127.0).unsqueeze(1)
    probe = x[rows].to(torch.float64)
    absmax = probe.abs().amax(dim=1)
    scale = (absmax / 127.0).clamp_min(torch.finfo(torch.float64).tiny)
    codes = (probe / scale[:, None]).round().clamp(-127, 127)
    expected = (codes * scale[:, None]) @ weight64.t()
    if kernel.bias is not None:
        expected = expected + kernel.bias.to(torch.float64)
    return expected


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="bitsandbytes INT8 path is CUDA-only")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_bitsandbytes_int8_prefill_peak_scratch_is_bounded(dtype: torch.dtype):
    """A 4096x2048 prefill must not materialize full-width FP32 scratch copies.

    Unmodified base peaks at 136.1 MiB for both activation dtypes: the
    quantizer keeps ~96 MiB of FP32 activation intermediates and the epilogue
    keeps four full FP32 output tiles. The bounded path peaks at 80 MiB (BF16)
    and 96 MiB (FP32), so the 112 MiB budget fails on the base and passes with
    the fix.
    """

    in_features, out_features, rows = 2048, 2048, 4096
    kernel = _prefill_kernel(dtype, in_features=in_features, out_features=out_features).cuda()
    x = torch.randn(rows, in_features, device="cuda", dtype=dtype)

    out, peak = _measured_forward_peak(kernel, x)

    assert out.shape == (rows, out_features)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    assert peak <= 112 << 20, f"INT8 prefill peak {peak / 2**20:.1f} MiB exceeds 112 MiB"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="bitsandbytes INT8 path is CUDA-only")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_bitsandbytes_int8_chunked_prefill_matches_independent_oracle(dtype: torch.dtype):
    """The chunked quantizer and epilogue match an independent FP64 A8W8 oracle."""

    in_features, out_features, rows = 2048, 2048, 4096
    kernel = _prefill_kernel(dtype, in_features=in_features, out_features=out_features).cuda()
    x = torch.randn(rows, in_features, device="cuda", dtype=dtype) * 4.0
    x[0] *= 9000.0  # huge-magnitude row, as in the native quantizer boundary tests
    x[1].zero_()

    with torch.inference_mode():
        out = kernel(x)

    probe = torch.tensor([0, 1, rows - 1], device="cuda")
    expected = _a8w8_row_oracle(kernel, x, probe).to(dtype)
    actual = out[probe].to(torch.float64)
    reference = expected.to(torch.float64)
    denom = reference.abs().amax(dim=1).clamp_min(1e-6)
    error = ((actual - reference).abs().amax(dim=1) / denom).max().item()
    assert error <= 2e-3, f"max relative row error {error}"


def test_int8_chunked_fp32_quantizer_matches_unchunked_expression(monkeypatch):
    """Forced ragged chunks must preserve every code and row absmax bit-for-bit."""

    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    # Force the bounded path and ragged 3-row chunks even for a small fixture.
    monkeypatch.setattr(bnb_module, "_INT8_FP32_QUANT_COMPACT_MAX_ELEMENTS", 0)
    monkeypatch.setattr(bnb_module, "_INT8_FP32_QUANT_CHUNK_ELEMENTS", 3 * 64)

    torch.manual_seed(5841)
    rows = 7
    x = torch.randn(rows, 64, dtype=torch.float32)
    x[0] = 0.0  # zero row keeps the unit denominator
    x[1] = 2.0**-149  # FP32 subnormal row
    x[2, 0] = 2.0**120  # huge magnitude row
    original = x.clone()

    codes, stats, outliers = _int8_vectorwise_quant_fp32(x)

    assert outliers is None
    # The bounded path must not mutate an FP32 input in place.
    assert torch.equal(x, original)
    # Independent unchunked expression.
    x_fp32 = x.to(torch.float32)
    expected_stats = x_fp32.abs().amax(dim=1)
    safe = torch.where(expected_stats == 0, torch.ones_like(expected_stats), expected_stats)
    expected_codes = (x_fp32 / safe[:, None] * 127.0).round().clamp(-127, 127).to(torch.int8)
    assert torch.equal(stats, expected_stats)
    assert torch.equal(codes, expected_codes)
    # The trigger actually split the fixture into ragged 3-row chunks.
    assert rows > 3 and 3 * 64 < rows * 64


def test_int8_grad_enabled_forward_stays_differentiable(monkeypatch):
    """Bounded inference scratch must not replace the autograd expression."""

    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    # Force the large-activation bounded path; the grad guard must still take
    # the out-of-place differentiable branch.
    monkeypatch.setattr(bnb_module, "_INT8_FP32_QUANT_COMPACT_MAX_ELEMENTS", 0)

    linear = nn.Linear(64, 16, bias=True)
    kernel = BitsAndBytesLinear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=64,
        out_features=16,
        bias=True,
        dtype=torch.float32,
    ).eval()
    kernel.pack_original(linear=linear, scales=None, zeros=None)
    kernel.post_init()

    x = torch.randn(8, 64, dtype=torch.float32, requires_grad=True)
    out = kernel(x)
    assert out.requires_grad
    out.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_int8_pack_borrows_source_for_chunked_quantization(monkeypatch, dtype):
    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    monkeypatch.setattr(bnb_module, "_INT8_FP32_QUANT_COMPACT_MAX_ELEMENTS", 0)
    monkeypatch.setattr(bnb_module, "_INT8_FP32_QUANT_CHUNK_ELEMENTS", 3 * 64)
    linear = nn.Linear(64, 8, bias=False, dtype=dtype)
    with torch.no_grad():
        linear.weight[0].zero_()
        linear.weight[1, 0] = torch.finfo(dtype).max
    original = linear.weight.detach().clone()
    kernel = BitsAndBytesLinear(
        bits=8, group_size=-1, sym=True, desc_act=False,
        in_features=64, out_features=8, bias=False, dtype=dtype,
    )
    sources = []

    def observe(source):
        sources.append((source.data_ptr(), source.dtype))
        return _int8_vectorwise_quant_fp32(source)

    monkeypatch.setattr(bnb_module, "_int8_vectorwise_quant_fp32", observe)
    kernel.pack_original(linear, None, None)
    stats = original.float().abs().amax(dim=1)
    safe = torch.where(stats == 0, 1.0, stats)
    codes = (original.float() / safe[:, None] * 127).round().clamp(-127, 127).to(torch.int8)
    assert torch.equal(kernel.weight, codes)
    assert torch.equal(kernel.weight_scb, stats)
    assert torch.equal(linear.weight, original)
    assert sources == [(linear.weight.data_ptr(), dtype)]


def test_int8_epilogue_releases_scratch_between_chunks(monkeypatch):
    import weakref

    backend = sys.modules[BitsAndBytesLinear.__module__]
    monkeypatch.setattr(backend, "_INT8_EPILOGUE_SINGLE_CHUNK_MAX_ELEMENTS", 0)
    monkeypatch.setattr(backend, "_INT8_EPILOGUE_CHUNK_ELEMENTS", 32)
    scale = backend._int8_fp32_epilogue_scale
    previous = []

    def tracked(*args):
        assert all(ref() is None for ref in previous)
        chunk = scale(*args)
        previous.append(weakref.ref(chunk))
        return chunk

    monkeypatch.setattr(backend, "_int8_fp32_epilogue_scale", tracked)
    product = torch.arange(80, dtype=torch.int32).view(10, 8)
    out = backend._int8_chunked_fp32_epilogue(
        product, torch.full((10,), 127.0), torch.full((8,), 127.0), bias=torch.ones(8),
    )
    assert len(previous) == 3
    assert torch.equal(out, product.half() + 1)


@torch.inference_mode()
def test_int8_misaligned_recompute_releases_weight_tiles():
    from tests.kernels.test_torch_int8_repack_scratch import _LiveBytesProbe

    # The CUDA fallback for K divisible by four but not sixteen shares
    # the CPU recompute. Include two full tiles and a short final tile.
    layer = _prefill_kernel(torch.float32, in_features=1028, out_features=512)
    x = torch.randn(32, 1028)
    probe = _LiveBytesProbe(ignore=(x, *layer.buffers()))
    with probe:
        actual = layer._int8_dequant_tiled_forward(x, layer.bias)
    reference = x.double() @ (layer.weight.double() / 127 * layer.weight_scb[:, None]).T
    torch.testing.assert_close(actual, (reference + layer.bias).float(), rtol=1e-5, atol=2e-6)
    # One private FP32 tile plus the output and product.
    assert probe.peak < 1.5 * 2**20, probe.peak


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocation accounting")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_int8_quantizer_releases_previous_row_codes(monkeypatch, dtype):
    backend = sys.modules[BitsAndBytesLinear.__module__]
    tile = 2 << 20
    monkeypatch.setattr(backend, "_INT8_NATIVE_QUANT_MAX_ELEMENTS", tile)
    monkeypatch.setattr(backend, "_INT8_FP32_QUANT_CHUNK_ELEMENTS", tile)
    # Two full tiles and a tail. A fixed row maximum keeps code values exact.
    x = torch.randint(-126, 127, (2049, 2048), device="cuda").to(dtype)
    x[:, 0] = 127

    def quantize():
        if dtype == torch.float16:
            return backend._int8_vectorwise_quant_native_chunked(x, in_features=x.shape[1])
        return _int8_vectorwise_quant_fp32(x)

    quantize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    codes, stats, _ = quantize()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert torch.equal(codes, x.to(torch.int8))
    assert torch.equal(stats, torch.full_like(stats, 127))
    # Besides the destination allow one code tile, the portable FP32
    # work tile if needed, and slack for stats and allocator rounding.
    scratch = tile if dtype == torch.float16 else 5 * tile
    assert peak <= codes.nbytes + scratch + (1 << 20), peak
