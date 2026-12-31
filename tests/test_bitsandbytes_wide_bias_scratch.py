# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound the 4-bit BitsAndBytes wide-bias fallback to row tiles.

The pre-fix wide-bias path dequantized the entire ``out_features x in_features``
weight on every forward.  These tests pin independent FP64 parity, the
multi-tile trigger, the wide-bias cancellation boundary, graph replay and the
peak ceilings that fail on the full-weight path.
"""

from __future__ import annotations

import sys
import warnings

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.bitsandbytes import (
    BITSANDBYTES_AVAILABLE,
    BitsAndBytesLinear,
)
from gptqmodel.nn_modules.qlinear.bitsandbytes_cuda import dequantize_4bit_rows
from gptqmodel.utils.kernel import KernelConfig
from tests.accelerator_gates import requires_nvidia_cuda


bnb = pytest.importorskip("bitsandbytes")

pytestmark = [
    pytest.mark.skipif(not BITSANDBYTES_AVAILABLE, reason="bitsandbytes backend unavailable"),
]

MIB = 1024**2


def _build_kernel(
    *,
    in_features: int,
    out_features: int,
    dtype: torch.dtype,
    blocksize: int = 64,
    compress: bool = True,
    bias_dtype: torch.dtype = torch.float32,
    bias_value: float | None = None,
):
    torch.manual_seed(71)
    linear = nn.Linear(in_features, out_features, bias=True).float().eval()
    if bias_value is not None:
        linear.bias.data.fill_(bias_value)
    with torch.no_grad():
        linear.weight.data.mul_(0.25)
    kernel = BitsAndBytesLinear(
        bits=4,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        format="nf4",
        block_size=blocksize,
        compress_statistics=compress,
        dtype=dtype,
        kernel=KernelConfig(bitsandbytes_triton=False),
        register_buffers=False,
    ).eval()
    linear.bias.data = linear.bias.data.to(bias_dtype)
    kernel.pack_original(linear=linear, scales=None, zeros=None)
    kernel.post_init()
    return kernel, linear


def _independent_decode(weight: torch.Tensor, quant_state) -> torch.Tensor:
    """Decode packed NF4 nibbles to FP64 without calling any GPTQModel kernel."""

    out_features, in_features = quant_state.shape
    count = out_features * in_features
    flat = weight.reshape(-1)
    indices = torch.arange(count, device=flat.device)
    byte = flat[indices // 2].long()
    nibble = torch.where(
        indices % 2 == 0, (byte >> 4) & 0xF, byte & 0xF
    )
    code = quant_state.code
    if code is None:
        code = bnb.functional.get_4bit_type(quant_state.quant_type, device="cpu")
    code = code.to(device=flat.device, dtype=torch.float64).reshape(-1)
    blocksize = int(quant_state.blocksize)
    absmax = quant_state.absmax
    if absmax.dtype == torch.uint8:
        nested = quant_state.state2
        block_indices = torch.arange(
            absmax.numel(), device=flat.device
        )
        scale = (
            nested.code.to(device=flat.device, dtype=torch.float64)[
                absmax.reshape(-1).long()
            ]
            * nested.absmax.to(device=flat.device, dtype=torch.float64).reshape(-1)[
                block_indices // int(nested.blocksize)
            ]
            + quant_state.offset.to(device=flat.device, dtype=torch.float64)
        )
    else:
        scale = absmax.to(device=flat.device, dtype=torch.float64).reshape(-1)
    return (code[nibble] * scale[indices // blocksize]).reshape(
        out_features, in_features
    )


def _peak_delta(fn) -> tuple[int, torch.Tensor]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline, out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="wide 4-bit bias is CUDA-only")
def test_wide_bias_4bit_tiled_peak_is_bounded(monkeypatch):
    """A 11008x4096 wide-bias layer must not materialize its full weight."""

    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    # Exercise the measured prefill tile path on either test GPU family.
    monkeypatch.setattr(bnb_module, "tuning_family", lambda device: "ada")

    in_features, out_features = 4096, 11008
    kernel, _ = _build_kernel(
        in_features=in_features,
        out_features=out_features,
        dtype=torch.float16,
        compress=True,
    )
    kernel = kernel.cuda()
    torch.manual_seed(11)
    buffers_before = {
        name: (tensor.data_ptr(), tensor.numel(), tensor.dtype)
        for name, tensor in kernel.named_buffers()
    }

    # Decode: the full-weight fallback peaks at ~94 MiB beside a 20 KiB output;
    # the vendor FP32-activation path materializes no dense weight.
    x_decode = torch.randn(1, in_features, device="cuda", dtype=torch.float16)
    peak_decode, out_decode = _peak_delta(lambda: kernel(x_decode))
    assert out_decode.shape == (1, out_features)
    assert out_decode.dtype == torch.float16
    assert peak_decode <= 4 * MIB, (
        f"decode peaked at {peak_decode / MIB:.1f} MiB; "
        "the FP32-activation decode path must not materialize a dense weight"
    )

    # Prefill: the full-weight fallback peaks at ~215 MiB beside a 43 MiB output.
    x_prefill = torch.randn(2048, in_features, device="cuda", dtype=torch.float16)
    peak_prefill, out_prefill = _peak_delta(lambda: kernel(x_prefill))
    assert out_prefill.shape == (2048, out_features)
    assert out_prefill.dtype == torch.float16
    assert peak_prefill <= 112 * MIB, (
        f"prefill peaked at {peak_prefill / MIB:.1f} MiB; "
        "the full dequantized weight must not be materialized"
    )
    buffers_after = {
        name: (tensor.data_ptr(), tensor.numel(), tensor.dtype)
        for name, tensor in kernel.named_buffers()
    }
    assert buffers_after == buffers_before


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="wide 4-bit bias is CUDA-only")
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows", [16, 128])
def test_wide_bias_4bit_tiled_matches_fp64_oracle(monkeypatch, compressed, dtype, rows):
    """Forced multi-tile decode and prefill paths match an independent FP64 oracle."""

    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    # Force small aligned tiles so a 64x256 layer exercises many tiles.
    monkeypatch.setattr(
        bnb_module, "_WIDE_BIAS_DECODE_TILE_COLUMNS", {"ada": 16, "blackwell": 16}
    )
    monkeypatch.setattr(
        bnb_module, "_WIDE_BIAS_PREFILL_TILE_COLUMNS", {"ada": 16, "blackwell": 16}
    )
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_OUTFEATURES", 16)
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_FULL_BYTES", 0)

    in_features, out_features = 512, 64
    kernel, linear = _build_kernel(
        in_features=in_features,
        out_features=out_features,
        dtype=dtype,
        blocksize=64,
        compress=compressed,
    )
    kernel = kernel.cuda()
    quant_state = kernel._refresh_quant_state()
    tile_width = bnb_module._wide_bias_4bit_tile_width(quant_state, rows)
    assert tile_width < out_features, "test must exercise more than one row tile"
    assert tile_width > 0 and out_features % tile_width == 0

    torch.manual_seed(rows)
    x = torch.randn(rows, in_features, device="cuda", dtype=dtype)
    with torch.inference_mode():
        actual = kernel(x)

    decoded = _independent_decode(kernel.weight, quant_state)
    expected = (
        x.reshape(-1, in_features).to(torch.float64) @ decoded.t()
        + kernel.bias.to(torch.float64)
    ).to(dtype)
    assert actual.shape == (rows, out_features)
    assert actual.dtype == dtype
    tolerance = 4e-3 if dtype == torch.float16 else 2e-2
    scale = max(expected.to(torch.float64).abs().max().item(), 1.0)
    error = (actual.to(torch.float64) - expected.to(torch.float64)).abs().max().item()
    assert error <= tolerance * scale, f"max error {error} exceeds {tolerance * scale}"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="wide 4-bit bias is CUDA-only")
@pytest.mark.parametrize(
    ("in_features", "compress"),
    [(512, True), (520, False)],
)
@pytest.mark.parametrize("rows", [1, 17])
def test_wide_bias_4bit_tiled_cancellation_boundary(
    monkeypatch, in_features, compress, rows
):
    """A wide FP32 bias cancels across every tile boundary before FP16 rounding."""

    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    monkeypatch.setattr(
        bnb_module, "_WIDE_BIAS_DECODE_TILE_COLUMNS", {"ada": 16, "blackwell": 16}
    )
    monkeypatch.setattr(
        bnb_module, "_WIDE_BIAS_PREFILL_TILE_COLUMNS", {"ada": 16, "blackwell": 16}
    )
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_OUTFEATURES", 16)
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_FULL_BYTES", 0)

    out_features = 128
    linear = nn.Linear(in_features, out_features, bias=True).float().eval()
    with torch.no_grad():
        linear.weight.zero_()
        linear.weight[:, 0] = 1.0
        linear.bias.fill_(-32767.5)
    kernel = BitsAndBytesLinear(
        bits=4,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        format="nf4",
        block_size=64,
        compress_statistics=compress,
        dtype=torch.float16,
        kernel=KernelConfig(bitsandbytes_triton=False),
        register_buffers=False,
    ).eval()
    kernel.pack_original(linear=linear, scales=None, zeros=None)
    kernel.post_init()
    kernel = kernel.cuda()

    quant_state = kernel._refresh_quant_state()
    assert bnb_module._wide_bias_4bit_tile_width(quant_state, 1) < out_features

    x = torch.zeros(rows, in_features, device="cuda", dtype=torch.float16)
    x[:, 0] = 32768.0
    expected = (32768.0 + linear.bias.detach()).to(torch.float16).cuda()
    with torch.inference_mode():
        actual = kernel(x)
    torch.testing.assert_close(actual, expected.expand_as(actual), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="wide 4-bit bias is CUDA-only")
@pytest.mark.parametrize("rows", [1, 2, 3])
def test_wide_bias_4bit_fp32_decode_matches_fp64_oracle(monkeypatch, rows):
    """Small FP16 decode uses the vendor FP32-activation path without a dense weight."""

    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_FP16_DECODE_ROW34_MIN_BYTES", 0)
    in_features, out_features = 512, 512
    kernel, _ = _build_kernel(
        in_features=in_features,
        out_features=out_features,
        dtype=torch.float16,
        blocksize=64,
        compress=True,
    )
    kernel = kernel.cuda()

    def forbidden_tiled(*args, **kwargs):
        raise AssertionError("small decode must use the FP32-activation path")

    monkeypatch.setattr(kernel, "_wide_bias_4bit_tiled", forbidden_tiled)

    torch.manual_seed(rows)
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        actual = kernel(x)
    quant_state = kernel._refresh_quant_state()
    decoded = _independent_decode(kernel.weight, quant_state)
    expected = (
        x.reshape(-1, in_features).to(torch.float64) @ decoded.t()
        + kernel.bias.to(torch.float64)
    ).to(torch.float16)
    assert actual.shape == expected.shape
    assert actual.dtype == torch.float16
    scale = max(expected.to(torch.float64).abs().max().item(), 1.0)
    error = (actual.to(torch.float64) - expected.to(torch.float64)).abs().max().item()
    assert error <= 4e-3 * scale, f"max error {error} exceeds {4e-3 * scale}"


@pytest.mark.cuda
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="FP32 activation decode requires NVIDIA CUDA")
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("tiled", [False, True])
def test_wide_bias_4bit_misaligned_decode_preserves_weight_precision(
    monkeypatch, compressed, tiled
):
    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    # K=544 allows a compressed tile boundary every 512 output columns.
    in_features, out_features = 544, 1024
    monkeypatch.setattr(bnb_module, "tuning_family", lambda device: "ada")
    if tiled:
        monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_OUTFEATURES", 0)
        monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_FULL_BYTES", 0)
        monkeypatch.setattr(bnb_module, "_WIDE_BIAS_DECODE_TILE_COLUMNS", {"ada": 1024})

    code = 0.7229568362236023  # NF4 code 14, not exactly representable in FP16.
    linear = nn.Linear(in_features, out_features, dtype=torch.float32)
    with torch.no_grad():
        linear.weight.fill_(1)
        linear.weight[:, 0] = code
        linear.bias.fill_(1 - code * 32768)
    kernel = BitsAndBytesLinear(
        bits=4,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        format="nf4",
        block_size=64,
        compress_statistics=compressed,
        dtype=torch.float16,
        kernel=KernelConfig(bitsandbytes_triton=False),
        register_buffers=False,
    ).eval()
    kernel.pack_original(linear=linear, scales=None, zeros=None)
    kernel = kernel.cuda()

    row_ranges = []

    def record_tile(weight, quant_state, start, stop, **kwargs):
        row_ranges.append((start, stop))
        return dequantize_4bit_rows(weight, quant_state, start, stop, **kwargs)

    decoder_module = sys.modules[dequantize_4bit_rows.__module__]
    monkeypatch.setattr(decoder_module, "dequantize_4bit_rows", record_tile)

    x = torch.zeros(1, in_features, device="cuda", dtype=torch.float16)
    x[0, 0] = 32768
    with torch.inference_mode():
        actual = kernel(x)
    torch.testing.assert_close(actual, torch.ones_like(actual), rtol=0, atol=0)
    assert row_ranges == ([(0, 512), (512, 1024)] if tiled else [])


@pytest.mark.cuda
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="FP32 activation decode requires NVIDIA CUDA")
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 4])
def test_wide_bias_4bit_misaligned_decode_peak_is_bounded(
    monkeypatch, compressed, rows
):
    """A width that misses block alignment must not take the vendor fallback."""

    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    # Exercise the measured tile policy on NVIDIA CUDA.
    monkeypatch.setattr(bnb_module, "tuning_family", lambda device: "ada")

    in_features, out_features = 4128, 8192
    kernel, _ = _build_kernel(
        in_features=in_features,
        out_features=out_features,
        dtype=torch.float16,
        compress=compressed,
    )
    kernel = kernel.cuda()
    torch.manual_seed(rows)
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        peak, out = _peak_delta(lambda: kernel(x))
    assert out.shape == (rows, out_features)
    assert out.dtype == torch.float16
    assert not any(
        "not aligned for fast kernel" in str(warning.message)
        for warning in caught
    ), "misaligned decode must not enter the vendor slow fallback"
    assert peak <= 64 * MIB, (
        f"misaligned decode peaked at {peak / MIB:.1f} MiB; "
        "it must use the bounded tile path instead of the vendor fallback"
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="wide 4-bit bias is CUDA-only")
@pytest.mark.parametrize(
    ("rows", "in_features", "out_features", "tile_columns"),
    [(16, 512, 64, 16), (1, 544, 1024, 1024)],
)
def test_wide_bias_4bit_tiled_graph_replay_matches_eager(
    monkeypatch, rows, in_features, out_features, tile_columns
):
    """The row-tiled wide-bias loop is static enough for CUDA graph replay."""

    if rows == 1 and not requires_nvidia_cuda():
        pytest.skip("FP32 activation decode requires NVIDIA CUDA")
    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    monkeypatch.setattr(
        bnb_module, "_WIDE_BIAS_DECODE_TILE_COLUMNS", {"ada": tile_columns, "blackwell": tile_columns}
    )
    monkeypatch.setattr(
        bnb_module, "_WIDE_BIAS_PREFILL_TILE_COLUMNS", {"ada": 16, "blackwell": 16}
    )
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_OUTFEATURES", 16)
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_FULL_BYTES", 0)

    kernel, _ = _build_kernel(
        in_features=in_features,
        out_features=out_features,
        dtype=torch.float16,
        compress=True,
    )
    kernel = kernel.cuda()
    x = torch.randn(rows, in_features, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        eager_warm = kernel(x)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        captured = kernel(x)
    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.cuda.synchronize()
    with torch.inference_mode():
        eager = kernel(x)
    assert torch.equal(captured, eager)
    assert torch.isfinite(eager_warm).all()


@pytest.mark.parametrize("compressed", [False, True])
def test_dequantize_4bit_rows_matches_full_cpu(compressed):
    """The CPU/ROCm row-tile path matches the full decode bit-for-bit."""

    torch.manual_seed(93)
    weight = torch.randn(128, 256, dtype=torch.float16)
    packed, state = bnb.functional.quantize_4bit(
        weight,
        blocksize=64,
        compress_statistics=compressed,
        quant_type="nf4",
        quant_storage=torch.uint8,
    )
    full = bnb.functional.dequantize_4bit(packed, quant_state=state)
    # K=256 and the 64x256 nested block align every 64th row.
    for start, stop in ((0, 64), (64, 128)):
        tile = dequantize_4bit_rows(packed, state, start, stop)
        assert torch.equal(tile, full[start:stop])


@pytest.mark.parametrize("compressed", [False, True])
def test_dequantize_4bit_rows_partial_tail_cpu(compressed):
    """A trailing tile narrower than the tile width still matches full decode."""

    torch.manual_seed(94)
    weight = torch.randn(70, 512, dtype=torch.float16)
    packed, state = bnb.functional.quantize_4bit(
        weight,
        blocksize=64,
        compress_statistics=compressed,
        quant_type="nf4",
        quant_storage=torch.uint8,
    )
    full = bnb.functional.dequantize_4bit(packed, quant_state=state)
    width = 32 if compressed else 16
    for start in range(0, 70, width):
        stop = min(start + width, 70)
        tile = dequantize_4bit_rows(packed, state, start, stop)
        assert torch.equal(tile, full[start:stop])


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="wide 4-bit bias is CUDA-only")
@pytest.mark.parametrize("compressed", [False, True])
def test_wide_bias_4bit_tiled_partial_tail_matches_fp64_oracle(monkeypatch, compressed):
    """A layer whose output width is not a multiple of the tile width is exact."""

    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    monkeypatch.setattr(
        bnb_module, "_WIDE_BIAS_DECODE_TILE_COLUMNS", {"ada": 16, "blackwell": 16}
    )
    monkeypatch.setattr(
        bnb_module, "_WIDE_BIAS_PREFILL_TILE_COLUMNS", {"ada": 16, "blackwell": 16}
    )
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_OUTFEATURES", 16)
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_FULL_BYTES", 0)

    in_features, out_features = 512, 70
    kernel, _ = _build_kernel(
        in_features=in_features,
        out_features=out_features,
        dtype=torch.float16,
        blocksize=64,
        compress=compressed,
    )
    kernel = kernel.cuda()
    quant_state = kernel._refresh_quant_state()
    tile_width = bnb_module._wide_bias_4bit_tile_width(quant_state, 8)
    assert tile_width < out_features
    assert out_features % tile_width != 0, "test must exercise a partial tail tile"

    x = torch.randn(8, in_features, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        actual = kernel(x)
    decoded = _independent_decode(kernel.weight, quant_state)
    expected = (
        x.to(torch.float64) @ decoded.t() + kernel.bias.to(torch.float64)
    ).to(torch.float16)
    scale = max(expected.to(torch.float64).abs().max().item(), 1.0)
    error = (actual.to(torch.float64) - expected.to(torch.float64)).abs().max().item()
    assert error <= 4e-3 * scale, f"max error {error} exceeds {4e-3 * scale}"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="wide 4-bit bias is CUDA-only")
def test_wide_bias_4bit_tiled_grad_falls_back(monkeypatch):
    """A grad-enabled activation keeps the differentiable full-weight path."""

    bnb_module = sys.modules[BitsAndBytesLinear.__module__]
    monkeypatch.setattr(
        bnb_module, "_WIDE_BIAS_DECODE_TILE_COLUMNS", {"ada": 16, "blackwell": 16}
    )
    monkeypatch.setattr(
        bnb_module, "_WIDE_BIAS_PREFILL_TILE_COLUMNS", {"ada": 16, "blackwell": 16}
    )
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_OUTFEATURES", 16)
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_MIN_FULL_BYTES", 0)
    monkeypatch.setattr(bnb_module, "_WIDE_BIAS_FP16_DECODE_ROW34_MIN_BYTES", 0)

    in_features, out_features = 512, 64
    kernel, _ = _build_kernel(
        in_features=in_features,
        out_features=out_features,
        dtype=torch.float16,
        blocksize=64,
        compress=True,
    )
    kernel = kernel.cuda()

    original_tiled = kernel._wide_bias_4bit_tiled
    original_fp32 = kernel._wide_bias_4bit_fp32_activation
    returns = []

    def spy_tiled(*args, **kwargs):
        result = original_tiled(*args, **kwargs)
        returns.append(("tiled", result))
        return result

    def spy_fp32(*args, **kwargs):
        result = original_fp32(*args, **kwargs)
        returns.append(("fp32", result))
        return result

    monkeypatch.setattr(kernel, "_wide_bias_4bit_tiled", spy_tiled)
    monkeypatch.setattr(kernel, "_wide_bias_4bit_fp32_activation", spy_fp32)

    torch.manual_seed(17)
    x = torch.randn(4, in_features, device="cuda", dtype=torch.float16)
    x.requires_grad_(True)
    actual = kernel(x)
    assert actual.dtype == torch.float16
    assert actual.requires_grad
    assert returns, "grad-enabled forward must consult the wide-bias fast paths"
    assert all(result is None for _, result in returns), (
        "grad-enabled forward must decline the tiled and FP32-activation paths"
    )
    grad = torch.autograd.grad(actual.float().sum(), x)[0]
    quant_state = kernel._refresh_quant_state()
    decoded = _independent_decode(kernel.weight, quant_state)
    expected_grad = decoded.sum(dim=0).to(torch.float16)
    torch.testing.assert_close(grad, expected_grad.expand_as(grad), rtol=4e-3, atol=4e-3)
