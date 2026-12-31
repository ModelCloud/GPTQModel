# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AllSpark CUDA transient scratch bounds and tiled-cuBLAS parity.

The CUDA AllSpark GEMM has two transient workspaces: the split-K partial
buffer (only needed when a launch actually splits K) and the cuBLAS fallback's
dequantized RHS.  The latter used to be a full ``K * N * 2`` byte copy
(86 MiB for a 4096 x 11008 FP16 layer); it is now dequantized one bounded
output-column tile at a time.
"""

from __future__ import annotations

import gc

import pytest
import torch

from gptqmodel.utils import allspark as _allspark_module
from gptqmodel.utils.allspark import (
    allspark_gemm,
    allspark_repack,
    allspark_supported,
    prewarm_allspark_extension,
)
from gptqmodel.utils.rocm import IS_ROCM


pytestmark = pytest.mark.skipif(
    IS_ROCM or not allspark_supported(),
    reason="AllSpark CUDA (Ampere+) GPU required",
)

# The budget constant is new in this change; fall back to the same value so
# the memory regression still reaches its assertion against the base tree.
DEFAULT_BUDGET_BYTES = getattr(
    _allspark_module, "ALLSPARK_CUBLAS_SCRATCH_BUDGET_BYTES", 32 * 1024 * 1024
)


def _quant_case(k: int, n: int, dtype: torch.dtype, group_size: int = -1,
                zeros: bool = False, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(0, 256, (k, n), dtype=torch.int32, device="cuda", generator=gen)
    groups = 1 if group_size in (-1, k) else k // group_size
    scales = (
        torch.rand((groups, n), dtype=torch.float32, device="cuda", generator=gen) * 0.01
    ).to(dtype)
    if zeros:
        zero_codes = torch.randint(
            0, 256, (groups, n), dtype=torch.int32, device="cuda", generator=gen
        )
        zero_adj = zero_codes.to(dtype) - 128.0
        pk, ps, pz = allspark_repack(
            codes.to(torch.uint8), scales, n, k,
            zeros=zero_adj, group_size=group_size,
        )
        return codes, scales, zero_codes, pk, ps, pz
    pk, ps, _ = allspark_repack(
        codes.to(torch.uint8), scales, n, k, group_size=group_size
    )
    return codes, scales, None, pk, ps, None


def _raw_gemm(a, pk, ps, pz, n, group_size, threshold, budget):
    props = torch.cuda.get_device_properties(a.device)
    return torch.ops.gptqmodel_allspark.allspark_w8a16_gemm(
        a, pk, ps, pz,
        n, group_size, props.multi_processor_count, props.major * 10 + props.minor,
        threshold, pz is not None, True, None, budget,
    )


def _fp64_oracle(codes, scales, zero_codes, k, n, group_size, dtype):
    """FP64 matmul over the format's decoded weights, rounded to ``dtype``.

    The kernel dequantizes ``(code - zero) * scale`` in the activation dtype
    before the FP32 accumulation, so the oracle rounds that operand first.
    """
    groups = 1 if group_size in (-1, k) else k // group_size
    row_group = k // groups
    dense = torch.empty((k, n), dtype=torch.float64, device="cuda")
    for g in range(groups):
        start = g * row_group
        end = start + row_group
        zero = zero_codes[g].double() if zero_codes is not None else 128.0
        decoded = (codes[start:end].double() - zero) * scales[g].double()
        dense[start:end] = decoded.to(dtype).double()
    return dense


def _assert_within_oracle(out: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype):
    """Allow one output-dtype rounding ULP plus the 2e-3 arithmetic gate."""
    rounded = ref.to(dtype)
    ulp = (
        torch.nextafter(rounded, torch.full_like(rounded, float("inf"))).double()
        - rounded.double()
    ).abs()
    excess = ((out.double() - ref).abs() - ulp).clamp_min(0)
    assert torch.all(excess <= 2e-3 + 2e-3 * ref.abs()), float(excess.max())


def _peak_delta_mib(fn) -> tuple[object, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return result, (peak - baseline) / 2**20


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cublas_fallback_dequant_workspace_is_bounded(dtype):
    """M above the Ada/Blackwell cuBLAS threshold must stay within the budget.

    On ``origin/main`` the 4096 x 11008 fallback allocates a full 86 MiB
    dequantized RHS; the default budget bounds it to 32 MiB.
    """
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    k, n, m = 4096, 11008, 16385
    _, _, _, pk, ps, _ = _quant_case(k, n, dtype, seed=17)
    gen = torch.Generator(device="cuda").manual_seed(18)
    a = torch.randn(m, k, dtype=dtype, device="cuda", generator=gen) * 0.02

    # Warm up the allocator and cuBLAS handle before measuring.
    allspark_gemm(a, pk, ps, n)
    torch.cuda.synchronize()
    out, peak_mb = _peak_delta_mib(lambda: allspark_gemm(a, pk, ps, n))
    assert out.dtype == dtype
    out_mb = out.numel() * out.element_size() / 2**20
    scratch_mb = peak_mb - out_mb
    # 16385 rows forces cuBLAS on every supported architecture, so the
    # dequantized RHS workspace is really allocated (three 32-column tiles).
    assert scratch_mb > 24.0, (
        f"cuBLAS fallback did not materialize its dequant workspace: {scratch_mb:.1f} MiB"
    )
    assert scratch_mb <= DEFAULT_BUDGET_BYTES / 2**20 + 0.5, (
        f"cuBLAS dequant workspace {scratch_mb:.1f} MiB exceeds the "
        f"{DEFAULT_BUDGET_BYTES / 2**20:.0f} MiB budget"
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_size", [-1, 128])
@pytest.mark.parametrize("zeros", [False, True])
def test_tiled_cublas_matches_fp64_oracle(dtype, group_size, zeros):
    """Force several column tiles and compare against an independent FP64 oracle."""
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    k, n, m = 256, 512, 17
    codes, scales, zero_codes, pk, ps, pz = _quant_case(
        k, n, dtype, group_size=group_size, zeros=zeros, seed=31 + group_size
    )
    a = torch.randn(m, k, dtype=dtype, device="cuda") * 0.02
    # 256 * 2 bytes per output column -> 128 columns per 64 KiB tile: four
    # tiles, so every tile boundary and the tail are exercised.
    budget = 64 * 1024
    before = (pk.clone(), ps.clone(), None if pz is None else pz.clone())

    tiled = _raw_gemm(a, pk, ps, pz, n, group_size, 0, budget)
    tiled_again = _raw_gemm(a, pk, ps, pz, n, group_size, 0, budget)

    assert tiled.dtype == dtype
    assert torch.equal(tiled, tiled_again), "tiled cuBLAS path must be deterministic"
    # A memory knob must not alter the input tensors.
    assert torch.equal(pk, before[0])
    assert torch.equal(ps, before[1])
    if before[2] is not None:
        assert torch.equal(pz, before[2])

    dense = _fp64_oracle(codes, scales, zero_codes, k, n, group_size, dtype)
    ref = a.double() @ dense
    assert torch.isfinite(tiled).all()
    _assert_within_oracle(tiled, ref, dtype)


def test_tiled_cublas_matches_full_rhs_within_tolerance():
    """The tiled and full-RHS cuBLAS paths agree within the FP16 acceptance gate."""
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    dtype = torch.float16
    k, n, m = 1024, 2048, 33
    codes, scales, _, pk, ps, _ = _quant_case(k, n, dtype, seed=41)
    a = torch.randn(m, k, dtype=dtype, device="cuda") * 0.02
    tiled = _raw_gemm(a, pk, ps, None, n, -1, 0, 256 * 1024)
    full = _raw_gemm(a, pk, ps, None, n, -1, 0, 1 << 40)
    assert tiled.dtype == full.dtype
    torch.testing.assert_close(tiled, full, rtol=2e-3, atol=2e-3)
    dense = _fp64_oracle(codes, scales, None, k, n, -1, dtype)
    ref = a.double() @ dense
    _assert_within_oracle(tiled, ref, dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_splitk_workspace_is_not_materialized_when_grid_fills_device(dtype):
    """A 4096 x 11008 layer at M=1024 must not allocate the 43 MiB split-K C_tmp.

    The tile grid already covers at least five waves of SMs, so splitting K only
    added a partial buffer and a reduction pass.  ``origin/main`` materializes
    a padded ``M * N * 4`` byte C_tmp (43 MiB) here.
    """
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    k, n, m = 4096, 11008, 1024
    codes, scales, _, pk, ps, _ = _quant_case(k, n, dtype, seed=51)
    a = torch.randn(m, k, dtype=dtype, device="cuda") * 0.02
    allspark_gemm(a, pk, ps, n)
    torch.cuda.synchronize()
    out, peak_mb = _peak_delta_mib(lambda: allspark_gemm(a, pk, ps, n))
    assert out.dtype == dtype
    out_mb = out.numel() * out.element_size() / 2**20
    scratch_mb = peak_mb - out_mb
    assert scratch_mb <= 0.5, (
        f"split-K workspace should be 0 when the grid fills the device, "
        f"got {scratch_mb:.1f} MiB"
    )
    dense = _fp64_oracle(codes, scales, None, k, n, -1, dtype)
    for row in (0, m // 2, m - 1):
        ref = a[row].double() @ dense
        _assert_within_oracle(out[row], ref, dtype)


def test_tiled_cublas_survives_cuda_graph_capture():
    """The per-tile loop must not sync to the host, so graph capture is valid."""
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    dtype = torch.float16
    k, n, m = 256, 512, 8
    _, _, _, pk, ps, _ = _quant_case(k, n, dtype, seed=61)
    a = torch.randn(m, k, dtype=dtype, device="cuda") * 0.02
    budget = 64 * 1024  # four 128-column tiles

    def run():
        return _raw_gemm(a, pk, ps, None, n, -1, 0, budget)

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.cuda.synchronize()
    expected = run()
    torch.cuda.synchronize()
    assert torch.equal(captured, expected)


def test_allspark_gemm_rejects_bad_scratch_budget():
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    dtype = torch.float16
    _, _, _, pk, ps, _ = _quant_case(256, 256, dtype, seed=71)
    a = torch.randn(4, 256, dtype=dtype, device="cuda") * 0.02
    with pytest.raises(ValueError, match="positive"):
        allspark_gemm(a, pk, ps, 256, max_scratch_bytes=0)
    with pytest.raises(ValueError, match="positive"):
        allspark_gemm(a, pk, ps, 256, max_scratch_bytes=-1)
    with pytest.raises(TypeError, match="integer"):
        allspark_gemm(a, pk, ps, 256, max_scratch_bytes=1.5)
    with pytest.raises(TypeError, match="integer"):
        allspark_gemm(a, pk, ps, 256, max_scratch_bytes=True)
    with pytest.raises(RuntimeError, match="scratch budget must be positive"):
        _raw_gemm(a, pk, ps, None, 256, -1, 0, 0)


def test_empty_batch_then_real_row():
    """An empty first call must not poison the bounded scratch path."""
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    dtype = torch.float16
    k, n = 256, 512
    codes, scales, _, pk, ps, _ = _quant_case(k, n, dtype, seed=81)
    empty = torch.empty(0, k, dtype=dtype, device="cuda")
    out = allspark_gemm(empty, pk, ps, n)
    assert out.shape == (0, n) and out.dtype == dtype
    a = torch.randn(1, k, dtype=dtype, device="cuda") * 0.02
    row = allspark_gemm(a, pk, ps, n)
    assert row.shape == (1, n) and row.dtype == dtype
    dense = _fp64_oracle(codes, scales, None, k, n, -1, dtype)
    ref = a.double() @ dense
    _assert_within_oracle(row, ref, dtype)
