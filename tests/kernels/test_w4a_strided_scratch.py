# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound the W4A native kernels' strided-operand transient scratch.

The native packers, prepacked FP8 GEMM and NVFP4 decode used to copy each
strided operand into a contiguous tensor before launching.  They now read the
caller's strides directly (or keep the vectorized staging only where a column
stride prevents vector loads), so padded-row and column-strided views avoid an
input-sized copy while producing bitwise-identical results.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear import w4a_cuda, w4a_nvfp4_cuda
from tests.w4a_hardware_marks import CUDA_FP8, FP8_HARDWARE


MIB = 1024 * 1024


def _peak_bytes(fn, device):
    with torch.inference_mode():
        out = fn()
        del out
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        out = fn()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        del out
    return peak


def _bitwise_equal(left, right):
    if isinstance(left, tuple):
        return len(left) == len(right) and all(_bitwise_equal(a, b) for a, b in zip(left, right))
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if left.dtype.is_floating_point:
        int_dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[left.element_size()]
        return torch.equal(left.contiguous().view(int_dtype), right.contiguous().view(int_dtype))
    return torch.equal(left, right)


def _padded_rows(rows, width, dtype, extra=8):
    base = torch.randn((rows, width + extra), device="cuda", dtype=dtype)
    return base[:, :width]


def _column_strided(rows, width, dtype):
    base = torch.randn((rows, width * 2), device="cuda", dtype=dtype)
    return base[:, ::2]


def _strided_vector(vector, step=2):
    base = torch.empty((vector.numel() * step,), device="cuda", dtype=vector.dtype)
    view = base[::step]
    view.copy_(vector)
    return view


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@pytest.mark.parametrize("rows", [16, 2048])
@pytest.mark.parametrize("layout", ["padded_rows", "column_stride"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_fp8_pack_strided_view_matches_contiguous_and_bounds_peak(rows, layout, dtype):
    width = 2048
    x = _padded_rows(rows, width, dtype) if layout == "padded_rows" else _column_strided(rows, width, dtype)
    expected = w4a_cuda.fp8_pack(x.contiguous())
    actual = w4a_cuda.fp8_pack(x)
    assert _bitwise_equal(actual, expected)
    peak = _peak_bytes(lambda: w4a_cuda.fp8_pack(x), x.device)
    if layout == "padded_rows":
        # The old copy added a full input plane: 64 KiB at M=16, 8 MiB at M=2048.
        limit = (0.06 if rows == 16 else 8.0) * MIB
    else:
        # A column-strided view keeps the contiguous staging the vectorized
        # quantizer was tuned for, so its peak matches the pre-change path.
        limit = (0.25 if rows == 16 else 25.0) * MIB
    assert peak < limit, f"fp8_pack peaked at {peak / MIB:.2f} MiB"


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@pytest.mark.parametrize("rows", [16, 2048])
@pytest.mark.parametrize("layout", ["padded_rows", "column_stride", "permuted_3d"])
@torch.inference_mode()
def test_fp8_linear_strided_activation_matches_contiguous_and_bounds_peak(rows, layout):
    width, n = 2048, 2048
    dtype = torch.bfloat16
    if layout == "padded_rows":
        x = _padded_rows(rows, width, dtype)
    elif layout == "column_stride":
        x = _column_strided(rows, width, dtype)
    else:
        base = torch.randn((2, rows // 2, width), device="cuda", dtype=dtype)
        x = base.permute(1, 0, 2)
    weight = (torch.arange(width * n, device="cuda").reshape(width, n) % 5 - 2).to(torch.float8_e4m3fn)
    scales = torch.ones((width // 128, n), device="cuda", dtype=torch.float32)
    bias = torch.zeros((n,), device="cuda", dtype=torch.float32)

    expected = w4a_cuda.fp8_linear(x.contiguous(), weight, scales, bias)
    actual = w4a_cuda.fp8_linear(x, weight, scales, bias)
    assert _bitwise_equal(actual, expected)
    peak = _peak_bytes(lambda: w4a_cuda.fp8_linear(x, weight, scales, bias), x.device)
    # The contiguous staging is released before the GEMM output is allocated,
    # so even the column-strided arm peaks below the pre-change overlap.
    limit = (0.12 if rows == 16 else 13.0) * MIB
    assert peak < limit, f"fp8_linear peaked at {peak / MIB:.2f} MiB"


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@pytest.mark.parametrize("kind", ["q_rows", "weight_rows", "packed_rows", "scales_bias"])
@torch.inference_mode()
def test_fp8_prepacked_strided_operands_bitwise_and_bounds_peak(kind):
    rows, k, n = 1024, 2048, 2048
    output_dtype = torch.bfloat16
    q = (torch.arange(rows * k, device="cuda").reshape(rows, k) % 3 - 1).to(torch.float8_e4m3fn)
    row_scale = torch.ones((rows,), device="cuda", dtype=torch.float32)
    weight = (torch.arange(k * n, device="cuda").reshape(k, n) % 5 - 2).to(torch.float8_e4m3fn)
    scales = torch.ones((k // 128, n), device="cuda", dtype=torch.float32)
    bias = torch.zeros((n,), device="cuda", dtype=torch.float32)

    q_old, rs_old, w_old, sc_old, b_old = q, row_scale, weight, scales, bias
    if kind == "q_rows":
        base = torch.empty((rows, k + 8), device="cuda", dtype=q.dtype)
        q = base[:, :k]
        q.copy_(q_old)
    elif kind == "weight_rows":
        base = torch.empty((k, n + 8), device="cuda", dtype=weight.dtype)
        weight = base[:, :n]
        weight.copy_(w_old)
    elif kind == "packed_rows":
        w_old = torch.zeros((k // 8, n), device="cuda", dtype=torch.int32)
        base = torch.empty((k // 8, n + 8), device="cuda", dtype=torch.int32)
        weight = base[:, :n]
        weight.copy_(w_old)
    else:
        base = torch.empty((k // 128, n * 2), device="cuda", dtype=scales.dtype)
        scales = base[:, ::2]
        scales.copy_(sc_old)
        row_scale = _strided_vector(rs_old)
        bias = _strided_vector(b_old)

    expected = w4a_cuda.fp8_linear_prepacked(q_old, rs_old, w_old, sc_old, b_old, output_dtype)
    actual = w4a_cuda.fp8_linear_prepacked(q, row_scale, weight, scales, bias, output_dtype)
    assert _bitwise_equal(actual, expected)
    peak = _peak_bytes(
        lambda: w4a_cuda.fp8_linear_prepacked(q, row_scale, weight, scales, bias, output_dtype),
        q.device,
    )
    # The output is 4 MiB.  A contiguous copy added 2-4 MiB for the three
    # vectorizable padded-row operands; scales/bias add under 0.2 MiB.
    limit = (5.0 if kind != "scales_bias" else 4.5) * MIB
    assert peak < limit, f"{kind} prepacked peaked at {peak / MIB:.2f} MiB"


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@torch.inference_mode()
def test_fp8_prepacked_all_strided_operands_match_fp32_oracle():
    rows, k, n = 7, 256, 64
    q = (torch.arange(rows * k, device="cuda").reshape(rows, k) % 3 - 1).to(torch.float8_e4m3fn)
    weight = (torch.arange(k * n, device="cuda").reshape(k, n) % 5 - 2).to(torch.float8_e4m3fn)
    scales = torch.rand((k // 128, n), device="cuda", dtype=torch.float32)
    row_scale = torch.arange(1, rows + 1, device="cuda", dtype=torch.float32) / 4
    bias = (torch.arange(n, device="cuda") % 3 - 1).float()

    qv = torch.empty((rows, k * 2), device="cuda", dtype=q.dtype)[:, ::2]
    qv.copy_(q)
    wv = torch.empty((k, n + 8), device="cuda", dtype=weight.dtype)[:, :n]
    wv.copy_(weight)
    sv = torch.empty((k // 128, n * 2), device="cuda", dtype=scales.dtype)[:, ::2]
    sv.copy_(scales)
    rsv = _strided_vector(row_scale)
    bv = _strided_vector(bias)

    actual = w4a_cuda.fp8_linear_prepacked(qv, rsv, wv, sv, bv, torch.float32)
    expected = torch.zeros((rows, n), device="cuda", dtype=torch.float32)
    for group in range(k // 128):
        sl = slice(group * 128, (group + 1) * 128)
        expected += (q.float()[:, sl] @ weight.float()[sl]) * scales[group]
    expected = expected * row_scale[:, None] + bias
    torch.cuda.synchronize()
    # The kernel reduces 128-wide groups in 32-wide MMA steps, so the FP32
    # accumulation order differs from the Torch oracle at rounding level.
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@pytest.mark.parametrize("rows", [16, 2048])
@pytest.mark.parametrize("layout", ["padded_rows", "column_stride"])
@pytest.mark.parametrize("recipe", ["nvidia", "least_squares"])
@torch.inference_mode()
def test_nvfp4_pack_strided_input_matches_contiguous_and_bounds_peak(rows, layout, recipe):
    width = 2048
    dtype = torch.bfloat16
    x = _padded_rows(rows, width, dtype) if layout == "padded_rows" else _column_strided(rows, width, dtype)
    global_scale = torch.tensor(0.125, device="cuda", dtype=torch.float32)
    expected = w4a_nvfp4_cuda.nvfp4_pack_and_swizzle(x.contiguous(), global_scale, recipe=recipe)
    actual = w4a_nvfp4_cuda.nvfp4_pack_and_swizzle(x, global_scale, recipe=recipe)
    assert _bitwise_equal(actual, expected)
    peak = _peak_bytes(
        lambda: w4a_nvfp4_cuda.nvfp4_pack_and_swizzle(x, global_scale, recipe=recipe),
        x.device,
    )
    # The old copy added a full input plane: 64 KiB at M=16, 8 MiB at M=2048.
    limit = (0.07 if rows == 16 else 4.0) * MIB
    assert peak < limit, f"nvfp4_pack peaked at {peak / MIB:.2f} MiB"


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@torch.inference_mode()
def test_nvfp4_decode_strided_operands_match_contiguous_and_bounds_peak():
    rows, width = 1024, 2048
    dtype = torch.bfloat16
    x = torch.randn((rows, width), device="cuda", dtype=dtype)
    global_scale = torch.tensor(0.125, device="cuda", dtype=torch.float32)
    codes, scales = w4a_nvfp4_cuda.nvfp4_pack_and_swizzle(x, global_scale, recipe="nvidia")
    codes_rows = torch.empty((rows, codes.shape[1] + 8), device="cuda", dtype=codes.dtype)[:, : codes.shape[1]]
    codes_rows.view(torch.uint8).copy_(codes.view(torch.uint8))
    scales_cols = torch.empty((scales.shape[0], scales.shape[1] * 2), device="cuda", dtype=scales.dtype)[:, ::2]
    scales_cols.view(torch.uint8).copy_(scales.view(torch.uint8))

    expected = w4a_nvfp4_cuda.nvfp4_decode(codes, scales, global_scale, width, dtype)
    actual = w4a_nvfp4_cuda.nvfp4_decode(codes_rows, scales_cols, global_scale, width, dtype)
    assert _bitwise_equal(actual, expected)
    peak = _peak_bytes(
        lambda: w4a_nvfp4_cuda.nvfp4_decode(codes_rows, scales_cols, global_scale, width, dtype),
        x.device,
    )
    # Output is 4 MiB; the old copies added 1 MiB codes and 128 KiB scales.
    assert peak < 4.5 * MIB, f"nvfp4_decode peaked at {peak / MIB:.2f} MiB"


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@torch.inference_mode()
def test_fp8_linear_higher_rank_strided_view_matches_contiguous():
    width, n = 256, 64
    base = torch.randn((2, 2, 37, width), device="cuda", dtype=torch.bfloat16)
    x = base.permute(1, 2, 0, 3)
    assert not x.is_contiguous()
    weight = (torch.arange(width * n, device="cuda").reshape(width, n) % 5 - 2).to(torch.float8_e4m3fn)
    scales = torch.ones((width // 128, n), device="cuda", dtype=torch.float32)
    bias = torch.zeros((n,), device="cuda", dtype=torch.float32)
    expected = w4a_cuda.fp8_linear(x.contiguous(), weight, scales, bias)
    actual = w4a_cuda.fp8_linear(x, weight, scales, bias)
    assert _bitwise_equal(actual, expected)
