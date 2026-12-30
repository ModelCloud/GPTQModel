# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TritonV2 range-safe fallback bounds its FP32 weight and product scratch.

An FP16 activation whose decoded GPTQ weight exceeds the FP16 range takes the
range-safe wide decode.  The old fallback materialized the full FP32 weight
and the full FP32 activation/product planes; the bounded fallback decodes
output-column tiles and reduces bounded row chunks into one activation-dtype
output.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear import tritonv2
from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear, _wide_tile_plan
from gptqmodel.quantization import FORMAT
from tests.accelerator_gates import requires_nvidia_cuda


MIB = 1024**2
requires_cuda = pytest.mark.skipif(not requires_nvidia_cuda(), reason="NVIDIA CUDA required")

_PACK_CASES = (
    (2, torch.int8),
    (2, torch.int16),
    (2, torch.int32),
    (4, torch.int16),
    (4, torch.int32),
    (8, torch.int32),
)


def _scale_range(bits: int) -> tuple[float, float]:
    # maxq * upper bound exceeds the FP16 finite range (65504) while the
    # decoded weight stays inside FP32 and every stored scale fits FP16.
    if bits == 2:
        return 20000.0, 40000.0
    if bits == 4:
        return 5000.0, 10000.0
    return 300.0, 600.0


def _overflow_scale(bits: int) -> float:
    return {2: 32768.0, 4: 8192.0, 8: 512.0}[bits]


def _signed_word(word: int, dtype: torch.dtype) -> int:
    width = dtype.itemsize * 8
    return word if word < 1 << (width - 1) else word - (1 << width)


def _packed_word(bits: int, pack_bits: int, value: int) -> int:
    lanes = pack_bits // bits
    word = 0
    for lane in range(lanes):
        word |= (value & ((1 << bits) - 1)) << (lane * bits)
    return word


def _make_module(
    in_features: int,
    out_features: int,
    *,
    bits: int = 4,
    pack_dtype: torch.dtype = torch.int32,
    desc_act: bool = False,
    bias: bool = False,
    seed: int = 0,
    constant: bool = False,
):
    torch.manual_seed(seed)
    module = (
        TritonV2Linear(
            bits=bits,
            group_size=128,
            sym=True,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            format=FORMAT.GPTQ_V2,
            register_buffers=True,
            compile=False,
        )
        .to(device="cuda", dtype=torch.float16)
        .eval()
    )
    module.qzero_format(format=2)
    low, high = _scale_range(bits)
    with torch.no_grad():
        if constant:
            maxq = (1 << bits) - 1
            word = _signed_word(
                _packed_word(bits, pack_dtype.itemsize * 8, maxq),
                pack_dtype,
            )
            module.qweight.fill_(word)
            module.qzeros.zero_()
            module.scales.fill_(_overflow_scale(bits))
        else:
            info = torch.iinfo(pack_dtype)
            module.qweight.copy_(
                torch.randint(
                    info.min,
                    info.max + 1,
                    module.qweight.shape,
                    device="cuda",
                    dtype=pack_dtype,
                )
            )
            module.qzeros.copy_(
                torch.randint(
                    info.min,
                    info.max + 1,
                    module.qzeros.shape,
                    device="cuda",
                    dtype=pack_dtype,
                )
            )
            module.scales.uniform_(low, high)
        if desc_act:
            module.g_idx.copy_(module.g_idx[torch.randperm(in_features, device="cuda")])
            module.g_idx[0] = -1
        if bias:
            module.bias.uniform_(-0.1, 0.1)
    module.post_init()
    module._rocm_gemv_enabled = False
    module._rocm_gemm_enabled = False
    return module


def _force_tiling(monkeypatch, columns: int = 64):
    monkeypatch.setattr(tritonv2, "_WIDE_PREFILL_MIN_ROWS", 1)
    monkeypatch.setattr(tritonv2, "_WIDE_PREFILL_MIN_WEIGHT_BYTES", 0)
    monkeypatch.setattr(tritonv2, "_WIDE_PREFILL_COLUMNS", columns)
    monkeypatch.setattr(tritonv2, "_WIDE_PREFILL_WIDE_COLUMNS", columns)
    monkeypatch.setattr(tritonv2, "_WIDE_PREFILL_MAX_TILE_BYTES", columns * 256 * 4)
    monkeypatch.setattr(tritonv2, "_WIDE_PREFILL_CHUNK_BYTES", 256 * MIB)


def _peak_delta(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline, output


def _oracle_weight(module):
    bits = module.bits
    pack_bits = module.pack_dtype_bits
    pack_scale = pack_bits // bits
    word_bits = module.pack_dtype.itemsize * 8
    word_mask = (1 << word_bits) - 1
    maxq = (1 << bits) - 1
    shifts = torch.arange(pack_scale, dtype=torch.int64) * bits

    qweight = module.qweight.detach().cpu().to(torch.int64) & word_mask
    qzeros = module.qzeros.detach().cpu().to(torch.int64) & word_mask
    scales = module.scales.detach().cpu().to(torch.float64)
    groups = module.g_idx.detach().cpu().to(torch.int64)
    groups = torch.where(groups < 0, groups + scales.shape[0], groups)

    codes = (qweight.unsqueeze(1) >> shifts[None, :, None]) & maxq
    codes = codes.reshape(-1, qweight.shape[1])[: module.in_features]
    zeros = (qzeros.unsqueeze(-1) >> shifts[None, None, :]) & maxq
    zeros = zeros.reshape(qzeros.shape[0], -1)[:, : module.out_features]
    return (codes.double() - zeros[groups].double()) * scales[groups]


def test_tritonv2_wide_fallback_tile_plan(monkeypatch):
    assert _wide_tile_plan(4096, 4096, 1) is None
    assert _wide_tile_plan(4096, 4096, 1024) is None
    assert _wide_tile_plan(4096, 4096, 1536) is None
    assert _wide_tile_plan(4096, 4096, 2048) == (2048, 256 * MIB)
    assert _wide_tile_plan(4096, 4096, 4096) == (2048, 256 * MIB)
    assert _wide_tile_plan(11008, 4096, 2048) == (1024, 256 * MIB)
    assert _wide_tile_plan(4096, 11008, 2048) == (1024, 256 * MIB)
    assert _wide_tile_plan(28672, 4096, 2048) == (1024, 256 * MIB)
    # A batch whose FP32 activation plane exceeds the chunk budget stays untiled.
    assert _wide_tile_plan(28672, 4096, 4096) is None
    assert _wide_tile_plan(2048, 11008, 2048) == (2048, 256 * MIB)
    # A small full weight stays on the untiled path even for a large batch.
    assert _wide_tile_plan(2048, 4096, 2048) is None
    assert _wide_tile_plan(2048, 2048, 2048) is None
    # A wider tile than the 128 MiB budget is halved only when the
    # activation plane also fits the row chunk budget.
    assert _wide_tile_plan(65536, 4096, 2048) is None
    monkeypatch.setattr(tritonv2, "_WIDE_PREFILL_CHUNK_BYTES", 1 << 40)
    assert _wide_tile_plan(65536, 4096, 2048) == (512, 1 << 40)


@requires_cuda
@pytest.mark.parametrize("rows, limit_mib", [(2048, 116), (4096, 184)])
def test_tritonv2_range_fallback_bounds_weight_and_product_scratch(rows, limit_mib):
    module = _make_module(
        4096,
        4096,
        bits=4,
        bias=True,
        seed=11,
        constant=True,
    )
    x = torch.randn(rows, 4096, device="cuda", dtype=torch.float16) * 1e-4
    with torch.inference_mode():
        peak, output = _peak_delta(lambda: module(x))
    assert output.shape == (rows, 4096)
    assert output.dtype is torch.float16
    assert torch.isfinite(output).all()
    assert peak <= limit_mib * MIB, f"range fallback peaked {peak / MIB:.1f} MiB above {limit_mib} MiB"


@requires_cuda
@pytest.mark.parametrize(("bits", "pack_dtype"), _PACK_CASES)
@pytest.mark.parametrize("rows", [1, 128])
def test_tritonv2_range_fallback_matches_untiled_within_output_ulp(
    monkeypatch,
    bits,
    pack_dtype,
    rows,
):
    _force_tiling(monkeypatch)
    module = _make_module(
        256,
        512,
        bits=bits,
        pack_dtype=pack_dtype,
        desc_act=True,
        bias=True,
        seed=bits,
    )
    x = torch.randn(rows, 256, device="cuda", dtype=torch.float16) * 1e-4
    out_shape = (rows, 512)
    with torch.inference_mode():
        bounded = module(x)
        untiled = module._forward_dequantized(
            x,
            out_shape,
            None,
        )
    eps = torch.finfo(bounded.dtype).eps
    peak = max(untiled.detach().float().abs().max().item(), 1.0)
    delta = (bounded.float() - untiled.float()).abs().max().item()
    # Column tiling changes the GEMM shape and can move an output by a few
    # activation-dtype ULPs near cancellation; the FP64 oracle below is the
    # authoritative accuracy gate.
    assert delta <= 16 * eps * peak, f"max drift {delta:.3e} exceeds 16 ULPs of peak {peak:.3e}"


@requires_cuda
@pytest.mark.parametrize(("bits", "pack_dtype"), _PACK_CASES)
@pytest.mark.parametrize("rows", [1, 128])
def test_tritonv2_range_fallback_matches_fp64_oracle(
    monkeypatch,
    bits,
    pack_dtype,
    rows,
):
    _force_tiling(monkeypatch)
    module = _make_module(
        256,
        512,
        bits=bits,
        pack_dtype=pack_dtype,
        desc_act=True,
        bias=True,
        seed=17,
    )
    x = torch.randn(rows, 256, device="cuda", dtype=torch.float16) * 1e-4
    with torch.inference_mode():
        actual = module(x)
        weight = _oracle_weight(module)
        expected = x.detach().cpu().double() @ weight + module.bias.detach().cpu().double()
    eps = torch.finfo(actual.dtype).eps
    peak = max(expected.abs().max().item(), 1.0)
    delta = (actual.detach().cpu().double() - expected).abs().max().item()
    assert delta <= max(2 * eps * peak, 2e-3), f"max error {delta:.3e} exceeds {max(2 * eps * peak, 2e-3):.3e}"


@requires_cuda
def test_tritonv2_range_fallback_retains_no_dense_weight(monkeypatch):
    _force_tiling(monkeypatch)
    module = _make_module(
        256,
        512,
        bits=4,
        desc_act=False,
        bias=True,
        seed=23,
    )
    x = torch.randn(128, 256, device="cuda", dtype=torch.float16) * 1e-4
    with torch.inference_mode():
        first = module(x)
        for _ in range(3):
            again = module(x)
    assert torch.equal(first, again)
    expected = (module.in_features, module.out_features)
    for name, value in vars(module).items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            assert tuple(value.shape) not in (expected, expected[::-1]), name
    for name, value in module.named_buffers():
        if value.is_floating_point():
            assert tuple(value.shape) not in (expected, expected[::-1]), name


@requires_cuda
def test_tritonv2_range_fallback_keeps_autograd_path(monkeypatch):
    _force_tiling(monkeypatch)
    module = _make_module(256, 512, bits=4, bias=False, seed=31)
    x = (torch.randn(4, 256, device="cuda", dtype=torch.float16) * 1e-4).requires_grad_(True)
    out = module(x)
    (out * 1e-8).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@requires_cuda
def test_tritonv2_range_fallback_cuda_graph_replay(monkeypatch):
    _force_tiling(monkeypatch)
    module = _make_module(256, 512, bits=4, bias=True, seed=37)
    x = torch.randn(128, 256, device="cuda", dtype=torch.float16) * 1e-4
    with torch.inference_mode():
        for _ in range(2):
            module(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(x)
        x.copy_(torch.randn_like(x) * 2e-4)
        graph.replay()
        expected = module(x)
    assert torch.equal(captured, expected)
