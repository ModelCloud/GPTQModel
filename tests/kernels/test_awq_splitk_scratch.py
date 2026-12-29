# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ split-K scratch bounds and output parity.

The legacy AWQ GEMM and GEMMV2 kernels accumulate split-K partials in a
``[split_k, M, N]`` buffer.  Without chunking, a wide prefill layer scales
that transient allocation linearly with the row count.  These tests pin the
bounded scratch budget while checking the results against an independent
float64 dequantize-then-matmul oracle.
"""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.gemv_fast_awq import pack_intweight
from gptqmodel.quantization.awq.utils.packing_utils import AWQ_ORDER, pack_awq_columns
from gptqmodel.utils.awq import (
    awq_fast_gemm_forward_prefill,
    awq_gemm_forward,
    awq_gemmv2_forward,
    awq_runtime_available,
)
from gptqmodel.utils.gemv import calculate_zeros_width


GROUP_SIZE = 128
REL_TOL = 2e-3
MIB = 1024 * 1024

CUDA_REQUIRED = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="AWQ CUDA kernels require CUDA"
)


def _require_runtime():
    if not awq_runtime_available():
        pytest.skip("AWQ CUDA JIT extension entrypoint unavailable")


def _require_bf16():
    major, _minor = torch.cuda.get_device_capability()
    if major < 8:
        pytest.skip("AWQ BF16 GEMM requires compute capability >= 8.0")


def _rel_error(actual: torch.Tensor, oracle: torch.Tensor) -> float:
    actual64 = actual.detach().float().cpu().double()
    oracle64 = oracle.detach().float().cpu().double()
    numerator = (actual64 - oracle64).norm()
    denominator = oracle64.norm()
    if denominator == 0:
        return numerator.item()
    return (numerator / denominator).item()


def _peak_delta_bytes(fn) -> tuple[int, torch.Tensor]:
    with torch.inference_mode():
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base, out


def _build_gemm_buffers(in_features: int, out_features: int, seed: int = 0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = in_features // GROUP_SIZE
    codes = torch.randint(0, 16, (in_features, out_features), generator=generator, dtype=torch.int32)
    zeros = torch.randint(0, 16, (groups, out_features), generator=generator, dtype=torch.int32)
    scales = (torch.rand(groups, out_features, generator=generator, dtype=torch.float32) * 0.5 + 0.75).half()
    qweight = pack_awq_columns(codes, 4, order=AWQ_ORDER)
    qzeros = pack_awq_columns(zeros, 4, order=AWQ_ORDER)
    return codes, zeros, scales, qweight, qzeros


def _gemm_oracle(x, codes, zeros, scales, dtype):
    codes = codes.detach().cpu().double()
    zeros = zeros.detach().cpu().double()
    scales = scales.detach().cpu()
    group_index = torch.arange(codes.shape[0]) // GROUP_SIZE
    # Match the operand width the native kernel dequantizes into, then
    # accumulate the matrix product independently in float64.
    weight = (
        (codes - zeros[group_index]).to(dtype) * scales.to(dtype)[group_index]
    ).to(dtype).double()
    return x.detach().float().cpu().double() @ weight


def _build_gemv2_buffers(in_features: int, out_features: int, seed: int = 0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = in_features // GROUP_SIZE
    zeros_width = calculate_zeros_width(in_features, GROUP_SIZE, 8)
    codes = torch.randint(0, 16, (out_features, in_features), generator=generator, dtype=torch.int32)
    zeros = torch.randint(0, 16, (out_features, groups), generator=generator, dtype=torch.int32)
    scales = (torch.rand(out_features, groups, generator=generator, dtype=torch.float32) * 0.5 + 0.75).half()
    qweight = pack_awq_columns(codes, 4)
    qscales = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qscales[:, :groups] = scales
    padded_zeros = torch.zeros((out_features, zeros_width * 8), dtype=torch.int32)
    padded_zeros[:, :groups] = zeros
    qzeros = pack_awq_columns(padded_zeros, 4)
    return codes, zeros, scales, qweight, qscales, qzeros


def _gemv2_oracle(x, codes, zeros, scales):
    codes = codes.detach().cpu().double()
    zeros = zeros.detach().cpu().double()
    scales = scales.detach().cpu().double()
    group_index = torch.arange(codes.shape[1]) // GROUP_SIZE
    weight = (codes - zeros[:, group_index]) * scales[:, group_index]
    return x.detach().float().cpu().double() @ weight.T


def _build_gemv_fast_buffers(in_features: int, out_features: int, seed: int = 0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    groups = in_features // GROUP_SIZE
    zeros_width = calculate_zeros_width(in_features, GROUP_SIZE, 8)
    codes = torch.randint(0, 16, (out_features, in_features), generator=generator, dtype=torch.int32)
    scales = (torch.rand(groups, out_features, generator=generator, dtype=torch.float32) * 0.5 + 0.75).half()
    zeros = torch.randint(0, 16, (groups, out_features), generator=generator, dtype=torch.int32)
    offsets = (-scales.float() * zeros.float()).half()
    qscales = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qscales[:, :groups] = scales.T
    qzeros = torch.zeros((out_features, zeros_width * 8), dtype=torch.float16)
    qzeros[:, :groups] = offsets.T
    qweight = pack_intweight(codes.contiguous(), interleave=4, kstride=64)
    return codes, scales, offsets, qweight, qscales.T.contiguous(), qzeros.T.contiguous()


def _gemv_fast_oracle(x, codes, scales, offsets):
    codes = codes.detach().cpu().double()
    scales = scales.detach().cpu().double()
    offsets = offsets.detach().cpu().double()
    group_index = torch.arange(codes.shape[1]) // GROUP_SIZE
    weight = codes * scales[group_index].T + offsets[group_index].T
    return x.detach().float().cpu().double() @ weight.T


@CUDA_REQUIRED
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fused_reduce", [True, False])
def test_awq_gemm_chunked_splitk_bounds_scratch_and_matches_oracle(dtype, fused_reduce):
    _require_runtime()
    if dtype == torch.bfloat16:
        _require_bf16()

    in_features, out_features, rows = 128, 8192, 512
    codes, zeros, scales, qweight, qzeros = _build_gemm_buffers(in_features, out_features)
    qweight = qweight.cuda()
    qzeros = qzeros.cuda()
    scales = scales.cuda().to(dtype)
    x = torch.randn(rows, in_features, dtype=dtype, device="cuda")

    peak, out = _peak_delta_bytes(
        lambda: awq_gemm_forward(x, qweight, scales, qzeros, 8, True, fused_reduce)
    )
    assert out.dtype == dtype
    assert peak <= 96 * MIB, f"split-K partials exceeded 96 MiB: {peak / MIB:.2f} MiB"

    oracle = _gemm_oracle(x, codes, zeros, scales, dtype)
    error = _rel_error(out, oracle)
    assert error <= REL_TOL, f"relative error {error:.3e} exceeds {REL_TOL:.0e}"


@CUDA_REQUIRED
def test_awq_gemm_half_splitk_bounds_scratch_and_matches_oracle():
    _require_runtime()
    in_features, out_features, rows = 128, 16384, 512
    codes, zeros, scales, qweight, qzeros = _build_gemm_buffers(in_features, out_features)
    qweight = qweight.cuda()
    qzeros = qzeros.cuda()
    scales = scales.cuda()
    x = torch.randn(rows, in_features, dtype=torch.float16, device="cuda")

    peak, out = _peak_delta_bytes(
        lambda: awq_gemm_forward(x, qweight, scales, qzeros, 8, False, True)
    )
    assert peak <= 96 * MIB, f"half split-K partials exceeded 96 MiB: {peak / MIB:.2f} MiB"

    oracle = _gemm_oracle(x, codes, zeros, scales, torch.float16)
    error = _rel_error(out, oracle)
    assert error <= REL_TOL, f"relative error {error:.3e} exceeds {REL_TOL:.0e}"


@CUDA_REQUIRED
@pytest.mark.parametrize("fp32_output", [True, False])
def test_gemmv2_chunked_splitk_bounds_scratch_and_matches_oracle(fp32_output):
    _require_runtime()
    in_features, out_features, rows = 128, 8192, 512
    codes, zeros, scales, qweight, qscales, qzeros = _build_gemv2_buffers(
        in_features, out_features
    )
    qweight = qweight.cuda()
    qscales = qscales.cuda()
    qzeros = qzeros.cuda()
    x = torch.randn(rows, in_features, dtype=torch.float16, device="cuda")

    peak, out = _peak_delta_bytes(
        lambda: awq_gemmv2_forward(
            x, qweight, qscales, qzeros, GROUP_SIZE, 8, fp32_output=fp32_output
        )
    )
    assert peak <= 104 * MIB, f"split-K partials exceeded 104 MiB: {peak / MIB:.2f} MiB"
    assert out.dtype == (torch.float32 if fp32_output else torch.float16)

    oracle = _gemv2_oracle(x, codes, zeros, scales)
    error = _rel_error(out, oracle)
    assert error <= REL_TOL, f"relative error {error:.3e} exceeds {REL_TOL:.0e}"


@CUDA_REQUIRED
def test_gemv_fast_prefill_reuses_fp32_output_for_partials():
    _require_runtime()
    in_features, out_features, rows = 128, 8192, 32
    codes, scales, offsets, qweight, qscales, qzeros = _build_gemv_fast_buffers(
        in_features, out_features
    )
    qweight = qweight.cuda()
    qscales = qscales.cuda()
    qzeros = qzeros.cuda()
    x = torch.randn(rows, in_features, dtype=torch.float16, device="cuda")

    peak, out = _peak_delta_bytes(
        lambda: awq_fast_gemm_forward_prefill(
            x, qweight, qscales, qzeros, fp32_output=True
        )
    )
    assert out.dtype == torch.float32
    # A separate FP32 partial buffer would double the 1 MiB output allocation.
    assert peak < 1.5 * MIB, f"prefill allocated a second FP32 partial buffer: {peak / MIB:.2f} MiB"

    oracle = _gemv_fast_oracle(x, codes, scales, offsets)
    error = _rel_error(out, oracle)
    assert error <= REL_TOL, f"relative error {error:.3e} exceeds {REL_TOL:.0e}"
