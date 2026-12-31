# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AllSpark HIP/RDNA4 prefill scratch bounds and tiled-fallback parity.

The large-M, wide-N HIP fallback used to unpack the whole dense weight at once
and, for a wide bias, widened both the weight and the activation to FP32. The
fallback now dequantizes bounded output-column tiles; a bias wider than the
activation dtype uses the native fused epilogue instead.
"""

from __future__ import annotations

import gc

import pytest
import torch

from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
from gptqmodel.utils.allspark_hip import (
    allspark_hip_gemm,
    allspark_hip_repack,
    allspark_hip_repack_awq,
    allspark_hip_supported,
    prewarm_allspark_hip_extension,
)


pytestmark = pytest.mark.skipif(not allspark_hip_supported(), reason="gfx1200/gfx1201 ROCm GPU required")

BUDGET_BYTES = 48 * 1024 * 1024
ATOL = 2e-3
RTOL = 2e-3


@pytest.fixture(scope="module", autouse=True)
def _prewarm():
    assert prewarm_allspark_hip_extension(), "AllSpark HIP extension failed to build"


def _peak_mib(fn) -> tuple[object, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return result, (peak - baseline) / 2**20


def _oracle_weights(codes, scales, dtype, zeros=None):
    k, n = codes.shape
    if scales.ndim == 1:
        scales = scales.unsqueeze(0)
    groups = scales.shape[0]
    rows = k // groups
    if dtype == torch.float16:
        c = codes.to(torch.float16).reshape(groups, rows, n)
        s = scales.unsqueeze(1)
        z = 128.0 if zeros is None else zeros.to(torch.float16).unsqueeze(1)
        return ((c - z) * s).reshape(k, n)
    c = codes.to(torch.float32).reshape(groups, rows, n)
    s = scales.to(torch.float32).unsqueeze(1)
    z = 128.0 if zeros is None else zeros.to(torch.float32).unsqueeze(1)
    return ((c - z) * s).to(torch.bfloat16).reshape(k, n)


def _assert_rounded_close(out, ref, dtype):
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    rounded = ref.to(dtype)
    ulp = (torch.nextafter(rounded, torch.full_like(rounded, float("inf"))).double() - rounded.double()).abs()
    excess = ((out.double() - ref).abs() - ulp).clamp_min(0)
    assert torch.all(excess <= ATOL + RTOL * ref.abs()), float(excess.max())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_tiled_fallback_matches_fp64_oracle(dtype, kind):
    """Force many bounded output-column tiles, including a 16-column tail."""
    k, n, m, group_size = 256, 8208, 257, 32
    groups = k // group_size
    gen = torch.Generator(device="cuda").manual_seed(41 + group_size)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.int32, generator=gen)
    scales = (torch.rand((groups, n), device="cuda", dtype=torch.float32, generator=gen) * 0.01).to(dtype)
    a = torch.randn(m, k, device="cuda", dtype=dtype, generator=gen)
    budget = 256 * 1024

    if kind == "gptq":
        packed, packed_scales, _ = allspark_hip_repack(codes.to(torch.uint8), scales, n, k, group_size=group_size)
        zeros = None
        packed_zeros = None
    else:
        zeros = torch.randint(0, 256, (groups, n), device="cuda", dtype=torch.int32, generator=gen)
        qweight, qzeros = pack_awq(codes, zeros, 8)
        packed, packed_scales, packed_zeros = allspark_hip_repack_awq(qweight, qzeros, scales, n, k, group_size)

    def run():
        return allspark_hip_gemm(
            a,
            packed,
            packed_scales,
            n,
            b_qzeros=packed_zeros,
            group_size=group_size,
            max_scratch_bytes=budget,
        )

    out = run()
    out_again = run()
    assert torch.equal(out, out_again), "tiled fallback must be deterministic"
    weights = _oracle_weights(codes, scales, dtype, zeros=zeros)
    ref = a.to(torch.float64) @ weights.to(torch.float64)
    _assert_rounded_close(out, ref, dtype)


def test_fallback_peak_scratch_stays_bounded():
    """The 4096x11008 fallback must not materialize the full 86 MiB weight."""
    k, n, m = 4096, 11008, 1025
    dtype = torch.float16
    gen = torch.Generator(device="cuda").manual_seed(71)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.uint8, generator=gen)
    scales = (torch.rand(n, device="cuda", dtype=torch.float32, generator=gen) * 0.01).to(dtype)
    packed, packed_scales, _ = allspark_hip_repack(codes, scales, n, k)
    a = torch.randn(m, k, device="cuda", dtype=dtype, generator=gen) * 0.02

    # Measure the platform's per-call BLAS workspace independently so the
    # bound is portable across ROCm versions.
    probe_weight = torch.randn(k, 32, device="cuda", dtype=dtype)
    probe_out = torch.empty(m, 32, device="cuda", dtype=dtype)
    _, blas_mib = _peak_mib(lambda: torch.mm(a, probe_weight, out=probe_out))

    out, peak_mib = _peak_mib(lambda: allspark_hip_gemm(a, packed, packed_scales, n))
    scratch_mib = peak_mib - out.numel() * out.element_size() / 2**20
    assert out.dtype == dtype
    # The dequantized weight tile is capped at 48 MiB; allow 16 MiB for
    # allocator and launch overhead around the BLAS workspace.
    assert scratch_mib <= BUDGET_BYTES / 2**20 + blas_mib + 16.0, (
        f"fallback scratch {scratch_mib:.1f} MiB exceeds bounded tile budget (BLAS workspace {blas_mib:.1f} MiB)"
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_wide_bias_prefill_avoids_dense_fp32_scratch(dtype):
    """A wide FP32 bias must use the native fused epilogue, not FP32 weights."""
    k, n, m = 4096, 11008, 1025
    gen = torch.Generator(device="cuda").manual_seed(73)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.uint8, generator=gen)
    scales = (torch.rand(n, device="cuda", dtype=torch.float32, generator=gen) * 0.01).to(dtype)
    packed, packed_scales, _ = allspark_hip_repack(codes, scales, n, k)
    a = torch.randn(m, k, device="cuda", dtype=dtype, generator=gen) * 0.02
    bias = torch.randn(n, device="cuda", dtype=torch.float32)

    out, peak_mib = _peak_mib(lambda: allspark_hip_gemm(a, packed, packed_scales, n, bias=bias))
    scratch_mib = peak_mib - out.numel() * out.element_size() / 2**20
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    assert scratch_mib <= 8.0, f"wide-bias prefill scratch {scratch_mib:.1f} MiB; expected native fused path"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_wide_bias_native_matches_fp64_oracle(dtype):
    k, n, m, group_size = 256, 8208, 257, 32
    groups = k // group_size
    gen = torch.Generator(device="cuda").manual_seed(79)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.uint8, generator=gen)
    scales = (torch.rand((groups, n), device="cuda", dtype=torch.float32, generator=gen) * 0.01).to(dtype)
    a = torch.randn(m, k, device="cuda", dtype=dtype, generator=gen)
    bias = torch.randn(n, device="cuda", dtype=torch.float32, generator=gen) * 4.0
    packed, packed_scales, _ = allspark_hip_repack(codes, scales, n, k, group_size=group_size)
    out = allspark_hip_gemm(a, packed, packed_scales, n, bias=bias, group_size=group_size)
    weights = _oracle_weights(codes, scales, dtype)
    ref = a.to(torch.float64) @ weights.to(torch.float64) + bias.to(torch.float64)[None, :]
    _assert_rounded_close(out, ref, dtype)


def test_partial_unpack_slices_match_full_dense():
    k, n, group_size = 256, 8208, 32
    dtype = torch.float16
    gen = torch.Generator(device="cuda").manual_seed(83)
    codes = torch.randint(
        0,
        256,
        (k, n),
        device="cuda",
        dtype=torch.int32,
        generator=gen,
    )
    zeros = torch.randint(
        0,
        256,
        (k // group_size, n),
        device="cuda",
        dtype=torch.int32,
        generator=gen,
    )
    scales = (
        torch.rand(
            (k // group_size, n),
            device="cuda",
            dtype=torch.float32,
            generator=gen,
        )
        * 0.01
    ).to(dtype)
    qweight, qzeros = pack_awq(codes, zeros, 8)
    packed, packed_scales, packed_zeros = allspark_hip_repack_awq(qweight, qzeros, scales, n, k, group_size)
    op = torch.ops.gptqmodel_allspark_hip.allspark_hip_unpack
    dense = op(packed, packed_scales, n, k, packed_zeros, group_size)
    for start, cols in ((4096, 512), (8192, 16)):
        part = op(packed, packed_scales, n, k, packed_zeros, group_size, start, cols)
        assert torch.equal(part, dense[:, start : start + cols])


def test_scratch_budget_rejects_bad_values_and_unaligned_ranges():
    k, n, m = 16, 16, 1
    dtype = torch.float16
    gen = torch.Generator(device="cuda").manual_seed(89)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.uint8, generator=gen)
    scales = torch.rand(n, device="cuda", dtype=dtype, generator=gen)
    packed, packed_scales, _ = allspark_hip_repack(codes, scales, n, k)
    a = torch.randn(m, k, device="cuda", dtype=dtype, generator=gen)
    with pytest.raises(ValueError, match="positive"):
        allspark_hip_gemm(a, packed, packed_scales, n, max_scratch_bytes=0)
    with pytest.raises(ValueError, match="positive"):
        allspark_hip_gemm(a, packed, packed_scales, n, max_scratch_bytes=-1)
    with pytest.raises(TypeError, match="integer"):
        allspark_hip_gemm(a, packed, packed_scales, n, max_scratch_bytes=True)
    with pytest.raises(TypeError, match="integer"):
        allspark_hip_gemm(a, packed, packed_scales, 16, max_scratch_bytes=1.5)

    op = torch.ops.gptqmodel_allspark_hip.allspark_hip_unpack
    with pytest.raises(RuntimeError, match="n_start"):
        op(packed, packed_scales, n, k, None, -1, 1, 8)
    with pytest.raises(RuntimeError, match="n_cols"):
        op(packed, packed_scales, n, k, None, -1, 0, 0)
