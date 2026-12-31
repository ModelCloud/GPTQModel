# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak-scratch regressions for quantization helpers.

The helper kernels keep their public math and output dtypes while bounding the
transient FP32 candidate planes:

* NVFP4 block-scale search and QDQ process bounded block slices;
* SmoothMSE shrink search normalizes a 1-D saliency vector once and evaluates
  independent output rows in bounded chunks;
* ``quantize_prepared`` reuses its rounding work plane for the affine result;
* held-out producer measurement decodes and compares bounded NVFP4 row groups.
"""

from __future__ import annotations

import math
import weakref
from contextlib import nullcontext

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.w4a_activation import W4AActivation
from gptqmodel.nn_modules.qlinear.w4a_boundary import NVFP4BoundaryQuantizer
from gptqmodel.quantization.activation_calibration import measure_nvfp4_producers
from gptqmodel.quantization.activation_floatx import (
    FP4_E2M1_MAX,
    FP8_E4M3_MAX,
    NVFP4_E4M3_SEARCH_RADIUS,
    _nvfp4_mse_quantize_block_chunk,
    _nvfp4_mse_quantize_blocks,
    fp8_token_qdq,
    nvfp4_block_qdq,
    nvfp4_global_scale,
)
from gptqmodel.quantization.config import (
    Fallback,
    FallbackStrategy,
    SmoothLog,
    SmoothMAD,
    SmoothOutlier,
    SmoothPercentile,
    SmoothPercentileAsymmetric,
    SmoothRowCol,
    SmoothSoftNorm,
)
from gptqmodel.quantization.fallback_smooth import (
    _normalize_weights,
    element_saliency_weights,
    mse_optimal_quant,
    smooth_block,
)
from gptqmodel.quantization.feed import iter_feed_chunks
from gptqmodel.quantization.quantizer import quantize_prepared
from gptqmodel_torch.mx import nearest_e2m1


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops during one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _cuda_peak_and_result(fn, device: torch.device):
    """Return one result and peak allocator growth after warmup."""
    for _ in range(2):
        fn()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    return peak, result


def _bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    return torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def _reference_nvfp4_block_qdq(
    x: torch.Tensor, global_scale: torch.Tensor | float, recipe: str
) -> torch.Tensor:
    """Unchunked block-16 QDQ reference matching the pre-chunking formula."""
    if x.numel() == 0:
        return x
    if x.shape[-1] % 16:
        raise ValueError("NVFP4 Linear input K must be divisible by 16.")
    x32 = x.float()
    peak = torch.linalg.vector_norm(x32, ord=float("inf"))
    if not bool(torch.isfinite(peak).all()):
        raise ValueError("NVFP4 Linear input contains NaN or infinity.")
    global_scale = torch.as_tensor(global_scale, device=x.device, dtype=torch.float32)
    if not bool(torch.isfinite(global_scale).all()) or bool((global_scale <= 0).any()):
        raise ValueError("NVFP4 global scale must be positive and finite.")
    blocks = x32.reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    block_amax = torch.linalg.vector_norm(
        blocks, ord=float("inf"), dim=-1, keepdim=True
    )
    _, block_exponent = torch.frexp(block_amax)
    block_exponent = block_exponent.to(torch.int32)
    best_error = torch.full_like(block_amax, torch.inf)
    best_local = torch.ones_like(block_amax).to(torch.float8_e4m3fn)
    best_values = torch.zeros_like(blocks)
    seeds = []

    def normalized(value):
        with torch.cuda.device(blocks.device) if blocks.is_cuda else nullcontext():
            return torch.ldexp(value, -block_exponent)

    def normalized_global_scale():
        scale = torch.as_tensor(global_scale, device=blocks.device)
        return normalized(torch.broadcast_tensors(scale, block_amax)[0])

    def evaluate(local):
        scale = local.float() * global_scale
        values = nearest_e2m1(blocks / scale)
        scaled_blocks = normalized(blocks)
        scaled_scale = normalized(scale)
        reconstructed = values * scaled_scale
        reconstructed = torch.where(
            values == 0, torch.zeros_like(reconstructed), reconstructed
        )
        error = (reconstructed - scaled_blocks).square().sum(dim=-1, keepdim=True)
        valid = torch.isfinite(scale) & (scale > 0)
        return values, torch.where(valid, error, torch.full_like(error, torch.inf))

    def require_finite(error):
        if not bool(torch.isfinite(error).all()):
            raise ValueError(
                "NVFP4 block-scale search produced no finite candidate; "
                "the activation magnitude is not representable."
            )

    def refine(values):
        denominator = values.square().sum(dim=-1, keepdim=True)
        optimal = (normalized(blocks) * values).sum(dim=-1, keepdim=True) / \
            denominator.clamp_min(1.0)
        inverse = optimal / normalized_global_scale()
        inverse = torch.where(
            denominator > 0,
            inverse.clamp(min=2.0**-9, max=FP8_E4M3_MAX),
            torch.ones_like(inverse),
        )
        return inverse.to(torch.float8_e4m3fn)

    maxima = (FP4_E2M1_MAX,) if recipe == "nvidia" else (4.0, FP4_E2M1_MAX)
    for maximum in maxima:
        inverse = block_amax / (maximum * global_scale)
        inverse = torch.where(
            block_amax > 0,
            inverse.clamp(min=2.0**-9, max=FP8_E4M3_MAX),
            torch.ones_like(inverse),
        )
        local = inverse.to(torch.float8_e4m3fn)
        values, error = evaluate(local)
        seeds.append((local, values))
        use = error < best_error
        best_error = torch.where(use, error, best_error)
        best_local = torch.where(use, local, best_local)
        best_values = torch.where(use, values, best_values)

    if recipe in {"nvidia", "four_six"}:
        require_finite(best_error)
    else:
        for _local, values in seeds:
            local = refine(values)
            values, error = evaluate(local)
            use = error < best_error
            best_error = torch.where(use, error, best_error)
            best_local = torch.where(use, local, best_local)
            best_values = torch.where(use, values, best_values)
        local = refine(best_values)
        values, error = evaluate(local)
        use = error < best_error
        best_error = torch.where(use, error, best_error)
        best_local = torch.where(use, local, best_local)
        best_values = torch.where(use, values, best_values)
        if recipe != "least_squares":
            center = best_local.view(torch.uint8).to(torch.int16)
            for offset in range(
                -NVFP4_E4M3_SEARCH_RADIUS, NVFP4_E4M3_SEARCH_RADIUS + 1
            ):
                candidate = (center + offset).clamp_(1, 126).to(torch.uint8).view(
                    torch.float8_e4m3fn
                )
                values, error = evaluate(candidate)
                use = error < best_error
                best_error = torch.where(use, error, best_error)
                best_local = torch.where(use, candidate, best_local)
                best_values = torch.where(use, values, best_values)
        require_finite(best_error)
    result = best_values * best_local.float()
    result.mul_(global_scale)
    return result.reshape_as(x).to(x.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "recipe", ["nvidia", "four_six", "least_squares", "least_squares_grid"]
)
def test_nvfp4_block_qdq_chunking_is_bitwise_identical(recipe, device):
    generator = torch.Generator(device=device).manual_seed(917)
    x = torch.randn((7, 256), generator=generator, device=device, dtype=torch.bfloat16)
    x[0].zero_()
    x[1, :16] = torch.linspace(0.0, 2.0, 16, device=device)
    global_scale = nvfp4_global_scale(x.float().abs().amax()).to(device)

    actual = nvfp4_block_qdq(x, global_scale, recipe)
    expected = _reference_nvfp4_block_qdq(x, global_scale, recipe)
    assert actual.dtype == x.dtype
    assert _bitwise_equal(actual, expected)


@pytest.mark.parametrize(
    ("recipe", "limit_mib"),
    [
        ("nvidia", 80.0),
        ("four_six", 80.0),
        ("least_squares", 80.0),
        ("least_squares_grid", 80.0),
    ],
)
def test_nvfp4_block_qdq_bounds_cpu_scratch(recipe, limit_mib):
    torch.manual_seed(1234)
    x = torch.randn((2048, 2048), dtype=torch.bfloat16)
    global_scale = nvfp4_global_scale(x.float().abs().amax()).float()
    with _LiveBytesProbe([x, global_scale]) as probe:
        out = nvfp4_block_qdq(x.reshape(1, 2048, 2048), global_scale, recipe)
    assert out.shape == (1, 2048, 2048)
    assert out.dtype == x.dtype
    assert probe.peak < limit_mib * MIB, (
        f"CPU NVFP4 QDQ ({recipe}) peaked at {probe.peak / MIB:.2f} MiB, "
        f"expected below {limit_mib:.0f} MiB"
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("recipe", "limit_mib"),
    [
        ("nvidia", 85.0),
        ("four_six", 85.0),
        ("least_squares", 85.0),
        ("least_squares_grid", 85.0),
    ],
)
def test_nvfp4_block_qdq_bounds_cuda_scratch(recipe, limit_mib):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVFP4 Torch QDQ scratch is measured on NVIDIA CUDA")
    device = torch.device("cuda")
    torch.manual_seed(1234)
    x = torch.randn((2048, 4096), device=device, dtype=torch.bfloat16)
    global_scale = nvfp4_global_scale(x.float().abs().amax()).to(device)
    peak, out = _cuda_peak_and_result(
        lambda: nvfp4_block_qdq(x.reshape(1, 2048, 4096), global_scale, recipe),
        device,
    )
    assert out.shape == (1, 2048, 4096)
    assert out.dtype == x.dtype
    assert peak < limit_mib * MIB, (
        f"CUDA NVFP4 QDQ ({recipe}) peaked at {peak / MIB:.2f} MiB, "
        f"expected below {limit_mib:.0f} MiB"
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("recipe", "limit_mib"),
    [
        ("nvidia", 44.0),
        ("four_six", 50.0),
        ("least_squares", 55.0),
        ("least_squares_grid", 55.0),
    ],
)
def test_nvfp4_block_chunk_bounds_candidate_planes(recipe, limit_mib, device):
    """A single search chunk keeps compact E2M1 candidates, not FP32 planes."""
    torch.manual_seed(1201)
    blocks = torch.randn(
        (128_000, 16), dtype=torch.float32, device=device
    )
    global_scale = nvfp4_global_scale(blocks.abs().amax()).to(device)

    if device == "cpu":
        with _LiveBytesProbe([blocks, global_scale]) as probe:
            local, values = _nvfp4_mse_quantize_block_chunk(
                blocks, global_scale, recipe
            )
        peak = probe.peak
    else:
        peak, (local, values) = _cuda_peak_and_result(
            lambda: _nvfp4_mse_quantize_block_chunk(
                blocks, global_scale, recipe
            ),
            torch.device(device),
        )
    assert local.shape == (128_000, 1)
    assert values.shape == (128_000, 16)
    assert values.dtype == torch.float32
    assert peak < limit_mib * MIB, (
        f"{device} NVFP4 chunk search ({recipe}) peaked at "
        f"{peak / MIB:.2f} MiB, expected below {limit_mib:.0f} MiB"
    )


def test_nvfp4_mse_block_chunk_boundaries_keep_identical_values():
    torch.manual_seed(401)
    blocks = torch.randn((2, 140000, 16), dtype=torch.float32)
    global_scale = nvfp4_global_scale(blocks.abs().amax()).float()
    local, values = _nvfp4_mse_quantize_blocks(blocks, global_scale)
    expected_local = torch.empty_like(local)
    expected_values = torch.empty_like(values)
    for row in range(blocks.shape[0]):
        row_local, row_values = _nvfp4_mse_quantize_blocks(
            blocks[row:row + 1], global_scale
        )
        expected_local[row:row + 1].copy_(row_local)
        expected_values[row:row + 1].copy_(row_values)
    assert _bitwise_equal(local, expected_local)
    assert _bitwise_equal(values, expected_values)


def test_nvfp4_block_qdq_chunk_boundaries_match_row_slices():
    torch.manual_seed(402)
    x = torch.randn((2048, 2048), dtype=torch.bfloat16)
    global_scale = nvfp4_global_scale(x.float().abs().amax()).float()
    actual = nvfp4_block_qdq(x, global_scale, "least_squares")
    expected = torch.empty_like(actual)
    for start in range(0, x.shape[0], 512):
        stop = min(x.shape[0], start + 512)
        expected[start:stop].copy_(
            nvfp4_block_qdq(x[start:stop], global_scale, "least_squares")
        )
    assert _bitwise_equal(actual, expected)


def test_nvfp4_noncontiguous_view_matches_contiguous_chunked_paths():
    torch.manual_seed(403)
    storage = torch.randn((2, 16, 132000), dtype=torch.float32)
    blocks = storage.transpose(1, 2)
    global_scale = nvfp4_global_scale(blocks.abs().amax()).float()

    local, values = _nvfp4_mse_quantize_blocks(
        blocks, global_scale, "least_squares"
    )
    expected_local, expected_values = _nvfp4_mse_quantize_blocks(
        blocks.contiguous(), global_scale, "least_squares"
    )
    assert _bitwise_equal(local, expected_local)
    assert _bitwise_equal(values, expected_values)

    actual = nvfp4_block_qdq(blocks, global_scale, "least_squares")
    expected = nvfp4_block_qdq(
        blocks.contiguous(), global_scale, "least_squares"
    )
    assert _bitwise_equal(actual, expected)


@pytest.mark.parametrize("form", ["channel", "element"])
def test_normalize_weights_1d_and_2d_agree_bitwise(form):
    rows, columns = 32, 128
    torch.manual_seed(501)
    channel = torch.rand(columns)
    repeated = channel.repeat(rows, 1)
    channel_norm = _normalize_weights(
        channel, rows, columns, device="cpu", dtype=torch.float32
    )
    element_norm = _normalize_weights(
        repeated, rows, columns, device="cpu", dtype=torch.float32
    )
    normalized = channel_norm if form == "channel" else element_norm
    assert normalized.shape == (rows, 1, columns)
    assert _bitwise_equal(channel_norm, element_norm)
    assert torch.isfinite(normalized).all()
    total = normalized.sum(dim=2)
    torch.testing.assert_close(total, torch.ones_like(total), rtol=1e-5, atol=1e-6)


def _smooth_mse_case(rows, columns, device):
    torch.manual_seed(601)
    block = torch.randn((rows, columns), dtype=torch.float16, device=device)
    qcfg = type("Q", (), {"sym": True})()
    weights = torch.rand(columns, dtype=torch.float32, device=device) + 0.1
    return block, qcfg, weights


def test_smooth_mse_bounds_cpu_scratch_and_matches_row_slices():
    rows, columns = 2048, 2048
    block, qcfg, weights = _smooth_mse_case(rows, columns, "cpu")
    with _LiveBytesProbe([block, weights]) as probe:
        dequant, scale, zero = mse_optimal_quant(
            block, qcfg, 15, steps=32, maxshrink=0.8, weights=weights
        )
    assert probe.peak < 150 * MIB, (
        f"CPU SmoothMSE peaked at {probe.peak / MIB:.2f} MiB, expected below 150 MiB"
    )
    expected_d = torch.empty_like(dequant)
    expected_s = torch.empty_like(scale)
    expected_z = torch.empty_like(zero)
    for start in range(0, rows, 1024):
        stop = min(rows, start + 1024)
        d, s, z = mse_optimal_quant(
            block[start:stop], qcfg, 15, steps=32, maxshrink=0.8, weights=weights
        )
        expected_d[start:stop].copy_(d)
        expected_s[start:stop].copy_(s)
        expected_z[start:stop].copy_(z)
    assert _bitwise_equal(dequant, expected_d)
    assert _bitwise_equal(scale, expected_s)
    assert _bitwise_equal(zero, expected_z)


@pytest.mark.cuda
def test_smooth_mse_bounds_cuda_scratch_and_matches_row_slices():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("SmoothMSE scratch peak is measured on NVIDIA CUDA")
    device = torch.device("cuda")
    rows, columns = 4096, 4096
    block, qcfg, weights = _smooth_mse_case(rows, columns, device)
    peak, (dequant, scale, zero) = _cuda_peak_and_result(
        lambda: mse_optimal_quant(
            block, qcfg, 15, steps=32, maxshrink=0.8, weights=weights
        ),
        device,
    )
    assert peak < 220 * MIB, (
        f"CUDA SmoothMSE peaked at {peak / MIB:.2f} MiB, expected below 220 MiB"
    )
    expected_d = torch.empty_like(dequant)
    expected_s = torch.empty_like(scale)
    expected_z = torch.empty_like(zero)
    for start in range(0, rows, 512):
        stop = min(rows, start + 512)
        d, s, z = mse_optimal_quant(
            block[start:stop], qcfg, 15, steps=32, maxshrink=0.8, weights=weights
        )
        expected_d[start:stop].copy_(d)
        expected_s[start:stop].copy_(s)
        expected_z[start:stop].copy_(z)
    assert _bitwise_equal(dequant, expected_d)
    assert _bitwise_equal(scale, expected_s)
    assert _bitwise_equal(zero, expected_z)


def test_smooth_mse_chunks_element_weights_and_row_limits():
    torch.manual_seed(602)
    rows, columns = 513, 4096
    block = torch.randn((rows, columns), dtype=torch.float16)
    qcfg = type("Q", (), {"sym": True})()
    weights = torch.rand((rows, columns), dtype=torch.float32) + 0.1
    limits = torch.linspace(0.5, 4.0, rows)

    for shape in ((rows,), (rows, 1), (1, rows)):
        limit = limits.reshape(shape)
        dequant, scale, zero = mse_optimal_quant(
            block, qcfg, 15, steps=8, maxshrink=0.8,
            weights=weights, value_limit=limit,
        )
        expected_d = torch.empty_like(dequant)
        expected_s = torch.empty_like(scale)
        expected_z = torch.empty_like(zero)
        for start in range(0, rows, 512):
            stop = min(rows, start + 512)
            d, s, z = mse_optimal_quant(
                block[start:stop], qcfg, 15, steps=8, maxshrink=0.8,
                weights=weights[start:stop],
                value_limit=limits[start:stop],
            )
            expected_d[start:stop].copy_(d)
            expected_s[start:stop].copy_(s)
            expected_z[start:stop].copy_(z)
        assert _bitwise_equal(dequant, expected_d)
        assert _bitwise_equal(scale, expected_s)
        assert _bitwise_equal(zero, expected_z)


def test_element_saliency_weights_reuses_one_owned_plane():
    torch.manual_seed(603)
    block = torch.randn((2048, 4096), dtype=torch.float32)
    source = block.clone()
    with _LiveBytesProbe([block]) as probe:
        actual = element_saliency_weights(block)
    expected = block.abs() + block.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    assert _bitwise_equal(actual, expected)
    assert _bitwise_equal(block, source)
    assert probe.peak < 40 * MIB, (
        f"element_saliency_weights peaked at {probe.peak / MIB:.2f} MiB, "
        "expected below 40 MiB"
    )


@pytest.mark.parametrize("groupwise", [False, True])
def test_quantize_prepared_bounds_cpu_scratch_and_matches_oracle(groupwise):
    torch.manual_seed(701)
    rows, columns, maxq = 512, 1024, 15
    x = torch.randn((rows, columns), dtype=torch.bfloat16)
    scale = torch.rand((rows, 1), dtype=torch.float32) + 0.1
    zero = torch.full((rows, 1), 8.0, dtype=torch.float32)
    with _LiveBytesProbe([x, scale, zero]) as probe:
        actual = quantize_prepared(x, scale, zero, maxq, groupwise)
    q = torch.round(x / scale)
    if groupwise:
        expected = scale * torch.clamp(q, -maxq, maxq)
    else:
        expected = scale * (torch.clamp(q + zero, 0, maxq) - zero)
    assert _bitwise_equal(actual, expected)
    assert probe.peak < 3 * MIB, (
        f"CPU quantize_prepared peaked at {probe.peak / MIB:.2f} MiB, expected below 3 MiB"
    )


@pytest.mark.cuda
@pytest.mark.parametrize("groupwise", [False, True])
def test_quantize_prepared_bounds_cuda_scratch_and_matches_oracle(groupwise):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("quantize_prepared scratch is measured on NVIDIA CUDA")
    device = torch.device("cuda")
    torch.manual_seed(701)
    rows, columns, maxq = 2048, 4096, 15
    x = torch.randn((rows, columns), dtype=torch.bfloat16, device=device)
    scale = torch.rand((rows, 1), dtype=torch.float32, device=device) + 0.1
    zero = torch.full((rows, 1), 8.0, dtype=torch.float32, device=device)
    peak, actual = _cuda_peak_and_result(
        lambda: quantize_prepared(x, scale, zero, maxq, groupwise),
        device,
    )
    q = torch.round(x / scale)
    if groupwise:
        expected = scale * torch.clamp(q, -maxq, maxq)
    else:
        expected = scale * (torch.clamp(q + zero, 0, maxq) - zero)
    assert _bitwise_equal(actual, expected)
    assert peak < 48 * MIB, (
        f"CUDA quantize_prepared peaked at {peak / MIB:.2f} MiB, expected below 48 MiB"
    )


@pytest.mark.parametrize("groupwise", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_quantize_prepared_scalar_grid_and_tensor_code_bounds(groupwise, device):
    torch.manual_seed(702)
    x = torch.randn((64, 256), dtype=torch.bfloat16, device=device) * 4.0
    scale = 0.37
    zero = 8.0
    code_lo = torch.full((64, 1), -9, dtype=torch.int32, device=device)
    code_hi = torch.full((64, 1), 9, dtype=torch.int32, device=device)

    actual = quantize_prepared(
        x, scale, zero, 15, groupwise, code_lo=code_lo, code_hi=code_hi
    )
    q = torch.round(x / scale)
    if groupwise:
        expected = scale * torch.clamp(q, code_lo, code_hi)
    else:
        expected = scale * (torch.clamp(q + zero, code_lo, code_hi) - zero)
    assert _bitwise_equal(actual, expected)


@pytest.mark.parametrize("groupwise", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_quantize_prepared_mixed_dtype_grid_matches_out_of_place(
    groupwise, device
):
    torch.manual_seed(703)
    x = torch.randn((64, 256), dtype=torch.float16, device=device)
    scale = torch.rand((64, 1), dtype=torch.float16, device=device) + 0.1
    zero = torch.full((64, 1), 8.0, dtype=torch.float32, device=device)
    code_lo = torch.full((64, 1), -9.0, dtype=torch.float32, device=device)
    code_hi = torch.full((64, 1), 9.0, dtype=torch.float32, device=device)

    actual = quantize_prepared(
        x, scale, zero, 15, groupwise, code_lo=code_lo, code_hi=code_hi
    )
    q = torch.round(x / scale)
    if groupwise:
        expected = scale * torch.clamp(q, code_lo, code_hi)
    else:
        expected = scale * (torch.clamp(q + zero, code_lo, code_hi) - zero)
    assert actual.dtype == expected.dtype
    assert _bitwise_equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_feed_pair_chunk_bounds_router_cast(device):
    experts, hidden, chunk_rows = 512, 4096, 128
    weight = torch.randn(
        (experts, hidden), dtype=torch.float16, device=device
    )
    logits = torch.zeros((chunk_rows, experts), device=device)

    class FakeRouter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = weight
            self.top_k = 1

        def forward(self, hidden_states):
            assert hidden_states.shape[0] == chunk_rows
            return logits

    def norm(hidden_states):
        return hidden_states

    def run():
        return next(iter_feed_chunks(
            FakeRouter(), norm, torch.float16, chunk_rows=chunk_rows
        ))

    if device == "cpu":
        with _LiveBytesProbe([weight, logits]) as probe:
            run()
        peak = probe.peak
    else:
        peak, _ = _cuda_peak_and_result(run, torch.device(device))
    assert peak < 12 * MIB, (
        f"FEED router difference cast peaked at {peak / MIB:.2f} MiB, "
        "expected below 12 MiB"
    )


@pytest.mark.parametrize("groupwise", [False, True])
def test_quantize_prepared_grad_matches_out_of_place(groupwise):
    torch.manual_seed(704)
    x = torch.randn((16, 32), dtype=torch.float32, requires_grad=True)
    scale = (torch.rand((16, 1), dtype=torch.float32) + 0.1).requires_grad_(True)
    zero = torch.full((16, 1), 8.0, dtype=torch.float32, requires_grad=True)

    actual = quantize_prepared(x, scale, zero, 15, groupwise)
    q = torch.round(x / scale)
    if groupwise:
        expected = scale * torch.clamp(q, -15, 15)
        inputs = (x, scale)
    else:
        expected = scale * (torch.clamp(q + zero, 0, 15) - zero)
        inputs = (x, scale, zero)
    assert _bitwise_equal(actual, expected)
    actual_grads = torch.autograd.grad(actual.square().sum(), inputs)
    expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert torch.equal(actual_grad, expected_grad)


def test_normalize_weights_grad_matches_no_grad_and_keeps_source():
    torch.manual_seed(705)
    rows, columns = 32, 128
    weights = torch.rand((rows, columns), dtype=torch.float32).requires_grad_(True)
    source = weights.detach().clone()

    actual = _normalize_weights(
        weights, rows, columns, device="cpu", dtype=torch.float32
    )
    expected = _normalize_weights(
        source, rows, columns, device="cpu", dtype=torch.float32
    )
    assert _bitwise_equal(actual, expected)
    assert _bitwise_equal(weights.detach(), source)
    grad = torch.autograd.grad(actual.sum(), weights)[0]
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize("device", DEVICES)
def test_nvfp4_grad_requiring_inputs_match_no_grad(device):
    torch.manual_seed(706)
    x = torch.randn((4, 128), dtype=torch.bfloat16, device=device)
    global_scale = nvfp4_global_scale(x.float().abs().amax()).to(device)
    blocks = torch.randn((2, 64, 16), dtype=torch.float32, device=device)
    block_scale = nvfp4_global_scale(blocks.abs().amax()).to(device)

    x_grad = x.clone().requires_grad_(True)
    blocks_grad = blocks.clone().requires_grad_(True)
    actual_qdq = nvfp4_block_qdq(x_grad, global_scale, "least_squares")
    actual_local, actual_values = _nvfp4_mse_quantize_blocks(
        blocks_grad, block_scale, "least_squares"
    )
    with torch.no_grad():
        expected_qdq = nvfp4_block_qdq(x, global_scale, "least_squares")
        expected_local, expected_values = _nvfp4_mse_quantize_blocks(
            blocks, block_scale, "least_squares"
        )
    assert _bitwise_equal(actual_qdq, expected_qdq)
    assert _bitwise_equal(actual_local, expected_local)
    assert _bitwise_equal(actual_values, expected_values)


def test_smooth_mse_grad_chunking_matches_row_slices():
    torch.manual_seed(707)
    rows, columns = 4, 600_000
    block = torch.randn(
        (rows, columns), dtype=torch.float16, requires_grad=True
    )
    weights = (
        torch.rand(columns, dtype=torch.float32) + 0.1
    ).requires_grad_(True)
    qcfg = type("Q", (), {"sym": True})()
    actual = mse_optimal_quant(
        block, qcfg, 15, steps=4, maxshrink=0.8, weights=weights
    )
    expected = [torch.empty_like(value) for value in actual]
    for row in range(rows):
        chunk = mse_optimal_quant(
            block[row:row + 1], qcfg, 15, steps=4, maxshrink=0.8, weights=weights
        )
        for target, source in zip(expected, chunk):
            target[row:row + 1].copy_(source)
    for actual_value, expected_value in zip(actual, expected):
        assert _bitwise_equal(actual_value, expected_value)
    grad = torch.autograd.grad(
        actual[0].sum() + actual[1].sum(), block, allow_unused=True
    )[0]
    assert grad is not None and torch.isfinite(grad).all()


def test_measure_nvfp4_producers_bounds_cpu_scratch(monkeypatch):
    rows, width = 4096, 512
    reference = torch.randn((rows, width), dtype=torch.float32)
    decoded_target = (reference * 0.5).clone()

    encoded = W4AActivation(
        "w4a_nvfp4",
        decoded_target,
        torch.empty((width // 128, ((rows + 127) // 128) * 128 * 8)),
        (rows, width),
        torch.float32,
        torch.tensor(1.0),
        "nvidia",
    )

    def fake_decode(self, dtype=None):
        return self.codes.to(dtype or self.model_dtype)

    monkeypatch.setattr(W4AActivation, "decode", fake_decode)

    class FakeBoundary(NVFP4BoundaryQuantizer):
        def __init__(self, key, value):
            super().__init__(key, device="cpu")
            self.value = value

        def forward(self, x, mode, **kwargs):
            return self.value

    class FakeModel(torch.nn.Module):
        def __init__(self, reference, quantizer):
            super().__init__()
            self.reference = reference
            self.quantizer = quantizer

        def forward(self, input_ids, use_cache=False):
            return self.quantizer(self.reference, "w4a_nvfp4")

    class FakeEmbedding:
        weight = torch.zeros(1)

    class FakeCore:
        def __init__(self, model):
            self.model = model

        def modules(self):
            return self.model.modules()

        def get_input_embeddings(self):
            return FakeEmbedding()

    quantizer = FakeBoundary("producer", encoded)
    core = FakeCore(FakeModel(reference, quantizer))
    with _LiveBytesProbe([reference, decoded_target]) as probe:
        stats = measure_nvfp4_producers(core, [torch.tensor([0])])
    row = stats["producer"]
    expected_sse = ((reference - decoded_target).double().square().sum()).item()
    expected_energy = reference.double().square().sum().item()
    assert row["calls"] == 1
    assert row["elements"] == reference.numel()
    assert math.isclose(row["sse"], expected_sse, rel_tol=1e-5)
    assert math.isclose(row["energy"], expected_energy, rel_tol=1e-5)
    assert math.isclose(
        row["amax"], reference.abs().amax().item(), rel_tol=1e-7
    )
    assert probe.peak < 8 * MIB, (
        f"measure_nvfp4_producers peaked at {probe.peak / MIB:.2f} MiB, "
        "expected below 8 MiB"
    )


def test_measure_nvfp4_producers_chunks_token_scale_and_noncontiguous_reference(
    monkeypatch,
):
    rows, width = 4096, 512
    reference_storage = torch.randn(
        (2, width, rows // 2), dtype=torch.float32
    ).permute(0, 2, 1)
    reference = reference_storage
    assert reference.shape == (2, rows // 2, width)
    assert not reference.is_contiguous()
    decoded_target = (reference * 0.5).contiguous().reshape(rows, width)
    token_scale = torch.linspace(0.5, 1.5, rows)
    decoded = decoded_target * token_scale[:, None]

    encoded = W4AActivation(
        "w4a_nvfp4",
        decoded_target,
        torch.empty((width // 128, ((rows + 127) // 128) * 128 * 8)),
        reference.shape,
        torch.float32,
        torch.tensor(1.0),
        "nvidia",
        token_scale=token_scale,
    )

    def fake_decode(self, dtype=None):
        out = self.codes.to(dtype or self.model_dtype)
        if self.token_scale is not None:
            out = out * self.token_scale[:, None]
        return out.reshape(self.shape)

    monkeypatch.setattr(W4AActivation, "decode", fake_decode)

    class FakeBoundary(NVFP4BoundaryQuantizer):
        def __init__(self, key, value):
            super().__init__(key, device="cpu")
            self.value = value

        def forward(self, x, mode, **kwargs):
            return self.value

    class FakeModel(torch.nn.Module):
        def __init__(self, reference, quantizer):
            super().__init__()
            self.reference = reference
            self.quantizer = quantizer

        def forward(self, input_ids, use_cache=False):
            return self.quantizer(self.reference, "w4a_nvfp4")

    class FakeEmbedding:
        weight = torch.zeros(1)

    class FakeCore:
        def __init__(self, model):
            self.model = model

        def modules(self):
            return self.model.modules()

        def get_input_embeddings(self):
            return FakeEmbedding()

    core = FakeCore(FakeModel(reference, FakeBoundary("producer", encoded)))
    with _LiveBytesProbe([reference, reference_storage, decoded_target]) as probe:
        stats = measure_nvfp4_producers(core, [torch.tensor([0])])
    row = stats["producer"]
    reference_rows = reference.reshape(rows, width)
    expected_sse = ((reference_rows - decoded).double().square().sum()).item()
    expected_energy = reference_rows.double().square().sum().item()
    assert row["calls"] == 1
    assert row["elements"] == reference_rows.numel()
    assert math.isclose(row["sse"], expected_sse, rel_tol=1e-5)
    assert math.isclose(row["energy"], expected_energy, rel_tol=1e-5)
    assert math.isclose(
        row["amax"], reference_rows.abs().amax().item(), rel_tol=1e-7
    )
    assert probe.peak < 16 * MIB, (
        f"token-scaled measure_nvfp4_producers peaked at "
        f"{probe.peak / MIB:.2f} MiB, expected below 16 MiB"
    )


_SMOOTH_METHODS = (
    ("percentile", lambda: SmoothPercentile(percentile=99.0)),
    ("asymmetric", lambda: SmoothPercentileAsymmetric(low=0.5, high=99.5)),
    ("mad", lambda: SmoothMAD(k=2.75)),
    ("outlier", lambda: SmoothOutlier(pct=1.0)),
    ("softnorm", lambda: SmoothSoftNorm(k=3.0)),
    ("log", lambda: SmoothLog(percentile=99.0, mu=8.0)),
)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("name,build", _SMOOTH_METHODS)
def test_smooth_block_chunked_matches_row_slices(name, build, dtype, device):
    """Wide blocks keep per-row arithmetic bitwise identical to row slices."""
    del name
    torch.manual_seed(731)
    rows, columns = 1025, 2048
    block = torch.randn((rows, columns), dtype=dtype, device=device) * 3.0
    fallback = Fallback(
        strategy=FallbackStrategy.RTN, threshold=True, smooth=build()
    )
    smoothed, scale_factor = smooth_block(
        block, fallback, group_size=columns, maxq=15
    )
    assert scale_factor is None

    expected = torch.empty_like(block)
    for start in range(0, rows, 512):
        stop = min(rows, start + 512)
        chunk, chunk_factor = smooth_block(
            block[start:stop], fallback, group_size=columns, maxq=15
        )
        assert chunk_factor is None
        expected[start:stop].copy_(chunk)
    assert _bitwise_equal(smoothed, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("axis", ["row", "col"])
def test_smooth_rowcol_chunked_matches_unchunked(axis, dtype, device):
    torch.manual_seed(732)
    rows, columns = 1025, 2048
    block = torch.randn((rows, columns), dtype=dtype, device=device) * 3.0
    fallback = Fallback(
        strategy=FallbackStrategy.RTN, smooth=SmoothRowCol(axis=axis)
    )
    smoothed, scale_factor = smooth_block(
        block, fallback, group_size=columns
    )

    if axis == "row":
        expected_factor = (
            block.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        )
    else:
        expected_factor = (
            block.pow(2).mean(dim=0, keepdim=True).sqrt().clamp(min=1e-8)
            .mean().view(1, 1)
        )
    expected = block / expected_factor
    assert _bitwise_equal(scale_factor, expected_factor)
    assert _bitwise_equal(smoothed, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32]
)
def test_fp8_token_qdq_chunked_matches_row_slices(dtype, device):
    torch.manual_seed(733)
    rows, width = 2500, 4096
    x = torch.randn((rows, width), dtype=dtype, device=device) * 4.0
    actual = fp8_token_qdq(x)

    expected = torch.empty_like(x)
    for start in range(0, rows, 512):
        stop = min(rows, start + 512)
        chunk = x[start:stop]
        x32 = chunk.float()
        amax = x32.abs().amax(dim=-1, keepdim=True)
        scale = amax / FP8_E4M3_MAX
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        rounded = (x32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(
            torch.float8_e4m3fn
        )
        expected[start:stop].copy_(
            (rounded.float() * scale).to(chunk.dtype)
        )
    assert _bitwise_equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_fp8_token_qdq_chunked_noncontiguous_matches_reference(device):
    torch.manual_seed(734)
    rows, width = 2500, 4096
    storage = torch.randn((width, rows), dtype=torch.bfloat16, device=device)
    x = storage.t()
    assert not x.is_contiguous()
    actual = fp8_token_qdq(x)
    x32 = x.float()
    amax = x32.abs().amax(dim=-1, keepdim=True)
    scale = amax / FP8_E4M3_MAX
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    rounded = (x32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(
        torch.float8_e4m3fn
    )
    expected = (rounded.float() * scale).to(x.dtype)
    assert _bitwise_equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_fp8_token_qdq_chunked_rejects_nonfinite_rows(bad_value, device):
    torch.manual_seed(741)
    rows, width = 2500, 4096
    x = torch.randn((rows, width), dtype=torch.bfloat16, device=device)
    x[-1, 0] = bad_value
    with pytest.raises(ValueError, match="NaN or infinity"):
        fp8_token_qdq(x)


def test_smooth_block_bounds_cpu_scratch_and_matches_slices():
    torch.manual_seed(735)
    rows, columns = 2048, 2048
    block = torch.randn((rows, columns), dtype=torch.float16) * 3.0
    fallback = Fallback(
        strategy=FallbackStrategy.RTN,
        threshold=True,
        smooth=SmoothMAD(k=2.75),
    )
    with _LiveBytesProbe([block]) as probe:
        smoothed, scale_factor = smooth_block(
            block, fallback, group_size=columns, maxq=15
        )
    assert scale_factor is None
    assert probe.peak < 50 * MIB, (
        f"CPU SmoothMAD peaked at {probe.peak / MIB:.2f} MiB, expected below 50 MiB"
    )
    expected = torch.empty_like(block)
    for start in range(0, rows, 512):
        stop = min(rows, start + 512)
        chunk, _ = smooth_block(
            block[start:stop], fallback, group_size=columns, maxq=15
        )
        expected[start:stop].copy_(chunk)
    assert _bitwise_equal(smoothed, expected)


def test_smooth_rowcol_col_bounds_cpu_scratch():
    torch.manual_seed(736)
    rows, columns = 2048, 2048
    block = torch.randn((rows, columns), dtype=torch.float16) * 3.0
    fallback = Fallback(
        strategy=FallbackStrategy.RTN, smooth=SmoothRowCol(axis="col")
    )
    with _LiveBytesProbe([block]) as probe:
        smoothed, scale_factor = smooth_block(
            block, fallback, group_size=columns
        )
    assert probe.peak < 12 * MIB, (
        f"CPU SmoothRowCol col peaked at {probe.peak / MIB:.2f} MiB, "
        "expected below 12 MiB"
    )
    col_rms = (
        block.pow(2).mean(dim=0, keepdim=True).sqrt().clamp(min=1e-8)
        .mean().view(1, 1)
    )
    assert _bitwise_equal(scale_factor, col_rms)
    assert _bitwise_equal(smoothed, block / col_rms)


def test_fp8_token_qdq_bounds_cpu_scratch_and_matches_oracle():
    torch.manual_seed(737)
    rows, width = 4096, 4096
    x = torch.randn((rows, width), dtype=torch.bfloat16) * 4.0
    with _LiveBytesProbe([x]) as probe:
        actual = fp8_token_qdq(x)
    assert probe.peak < 90 * MIB, (
        f"CPU fp8_token_qdq peaked at {probe.peak / MIB:.2f} MiB, "
        "expected below 90 MiB"
    )
    x32 = x.float()
    amax = x32.abs().amax(dim=-1, keepdim=True)
    scale = amax / FP8_E4M3_MAX
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    rounded = (x32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(
        torch.float8_e4m3fn
    )
    expected = (rounded.float() * scale).to(x.dtype)
    assert _bitwise_equal(actual, expected)


@pytest.mark.cuda
def test_smooth_block_bounds_cuda_scratch_and_matches_slices():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("smooth_block scratch peak is measured on NVIDIA CUDA")
    device = torch.device("cuda")
    torch.manual_seed(738)
    rows, columns = 2048, 2048
    block = torch.randn(
        (rows, columns), dtype=torch.float16, device=device
    ) * 3.0
    fallback = Fallback(
        strategy=FallbackStrategy.RTN,
        threshold=True,
        smooth=SmoothMAD(k=2.75),
    )
    peak, (smoothed, scale_factor) = _cuda_peak_and_result(
        lambda: smooth_block(block, fallback, group_size=columns, maxq=15),
        device,
    )
    assert scale_factor is None
    assert peak < 50 * MIB, (
        f"CUDA SmoothMAD peaked at {peak / MIB:.2f} MiB, expected below 50 MiB"
    )
    expected = torch.empty_like(block)
    for start in range(0, rows, 512):
        stop = min(rows, start + 512)
        chunk, _ = smooth_block(
            block[start:stop], fallback, group_size=columns, maxq=15
        )
        expected[start:stop].copy_(chunk)
    assert _bitwise_equal(smoothed, expected)


@pytest.mark.cuda
def test_smooth_rowcol_col_bounds_cuda_scratch():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("smooth_block scratch peak is measured on NVIDIA CUDA")
    device = torch.device("cuda")
    torch.manual_seed(739)
    rows, columns = 2048, 2048
    block = torch.randn(
        (rows, columns), dtype=torch.float16, device=device
    ) * 3.0
    fallback = Fallback(
        strategy=FallbackStrategy.RTN, smooth=SmoothRowCol(axis="col")
    )
    peak, (smoothed, scale_factor) = _cuda_peak_and_result(
        lambda: smooth_block(block, fallback, group_size=columns),
        device,
    )
    assert peak < 30 * MIB, (
        f"CUDA SmoothRowCol col peaked at {peak / MIB:.2f} MiB, "
        "expected below 30 MiB"
    )
    col_rms = (
        block.pow(2).mean(dim=0, keepdim=True).sqrt().clamp(min=1e-8)
        .mean().view(1, 1)
    )
    assert _bitwise_equal(scale_factor, col_rms)
    assert _bitwise_equal(smoothed, block / col_rms)


@pytest.mark.cuda
def test_fp8_token_qdq_bounds_cuda_scratch_and_matches_oracle():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("fp8_token_qdq scratch peak is measured on NVIDIA CUDA")
    device = torch.device("cuda")
    torch.manual_seed(740)
    rows, width = 4096, 4096
    x = torch.randn(
        (rows, width), dtype=torch.bfloat16, device=device
    ) * 4.0
    peak, actual = _cuda_peak_and_result(
        lambda: fp8_token_qdq(x), device
    )
    assert peak < 90 * MIB, (
        f"CUDA fp8_token_qdq peaked at {peak / MIB:.2f} MiB, "
        "expected below 90 MiB"
    )
    x32 = x.float()
    amax = x32.abs().amax(dim=-1, keepdim=True)
    scale = amax / FP8_E4M3_MAX
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    rounded = (x32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(
        torch.float8_e4m3fn
    )
    expected = (rounded.float() * scale).to(x.dtype)
    assert _bitwise_equal(actual, expected)
