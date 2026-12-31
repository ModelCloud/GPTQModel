# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and speed tests for the host FP64 Cholesky."""

import time

import pytest
import torch

from gptqmodel.utils.kernel import KernelConfig, configure_kernel
from gptqmodel_torch.linalg import fp64_cholesky, fp64_cholesky_supported
from gptqmodel_torch.linalg.fp64_cholesky import DIRECT_MAX, MIN_DIM
from tests.metal_linalg_helpers import SPEED_TOLERANCE, mx, rel, requires_metal


def _damped(n, *, seed=0, rows=None):
    """A YAQA-shaped Hessian: low-rank sketch plus the damping floor.

    ``rows < n`` reproduces the cancellation the trailing update has to
    survive, where ``A22`` collapses to the damping floor while the panel
    product stays order one.
    """

    generator = torch.Generator().manual_seed(seed)
    if rows is None:
        a = torch.randn(n, n, generator=generator, dtype=torch.float64)
        hessian = a @ a.T
    else:
        a = torch.randn(rows, n, generator=generator, dtype=torch.float64)
        hessian = a.T @ a
    hessian = hessian / hessian.diag().mean() + 0.01 * torch.eye(n, dtype=torch.float64)
    return ((hessian + hessian.T) / 2).contiguous()


def _time(call, repeats=3):
    call()
    call()
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    return (time.perf_counter() - start) / repeats


@requires_metal
@pytest.mark.parametrize("n", [2048, 3072])
@pytest.mark.parametrize("rows", [None, 256, 64])
def test_fp64_cholesky_reconstructs_the_hessian(n, rows):
    matrix = _damped(n, rows=rows)
    assert fp64_cholesky_supported(matrix)

    factor = fp64_cholesky(matrix)

    assert factor.dtype is torch.float64
    assert factor.device.type == "cpu"
    assert factor.shape == (n, n)
    assert torch.count_nonzero(torch.triu(factor, diagonal=1)) == 0
    assert bool(torch.isfinite(factor).all())
    # The quantizer consumes the reconstruction, so that is the invariant.
    assert rel(factor @ factor.mT, matrix) < 1e-13


@requires_metal
@pytest.mark.parametrize("n", [2048])
def test_fp64_cholesky_matches_torch_factor(n):
    matrix = _damped(n)
    expected = torch.linalg.cholesky(matrix)

    assert rel(fp64_cholesky(matrix), expected) < 1e-13


@requires_metal
@pytest.mark.parametrize("n", [2048, 2049, 2050, 2100])
def test_fp64_cholesky_handles_unaligned_sizes(n):
    """The gate is a floor, not an alignment: every ``n >= MIN_DIM`` factors.

    Blocks are chosen so that no ``mx.linalg.cholesky`` call reaches the
    corrupt ``>= 2048`` range, which is what lets an odd width work at all.
    """

    matrix = _damped(n)
    factor = fp64_cholesky(matrix)

    assert factor.shape == (n, n)
    assert torch.count_nonzero(torch.triu(factor, diagonal=1)) == 0
    assert bool(torch.isfinite(factor).all())
    assert rel(factor @ factor.mT, matrix) < 1e-13


@requires_metal
def test_direct_block_stays_inside_the_exact_range():
    # MLX 0.32.2 returns NaNs from 2048 rows up, so no block may reach it.
    assert DIRECT_MAX < 2048
    assert MIN_DIM >= DIRECT_MAX


def test_fp64_cholesky_mlx_scratch_stays_bounded():
    """The host CPU stream must not stage a recursive tree of MLX factors."""

    if not hasattr(mx, "get_peak_memory"):
        pytest.skip("MLX memory accounting is unavailable")
    n = 3072
    matrix = _damped(n, rows=256)
    baseline = mx.get_active_memory()
    mx.reset_peak_memory()
    factor = fp64_cholesky(matrix)
    peak = mx.get_peak_memory() - baseline
    # One 72 MiB operand plus a bounded panel/trailing workspace; the old
    # recursive concatenation path peaked at 162 MiB on this shape.
    assert peak <= int(1.9 * n * n * 8), f"MLX peak {peak / 2**20:.1f} MiB exceeded the bound"
    assert torch.count_nonzero(torch.triu(factor, diagonal=1)) == 0
    assert rel(factor @ factor.mT, matrix) < 1e-13


@requires_metal
def test_fp64_cholesky_supported_rejects_other_operands():
    assert not fp64_cholesky_supported(_damped(MIN_DIM - 1))
    # 1792 is inside the non-monotonic window below MIN_DIM where the blocked
    # shape has not amortised; it must stay on torch.
    assert not fp64_cholesky_supported(_damped(1792))
    assert not fp64_cholesky_supported(torch.zeros(2048, 2048, dtype=torch.float32))
    assert not fp64_cholesky_supported(torch.zeros(2048, 1024, dtype=torch.float64))
    assert not fp64_cholesky_supported(torch.zeros(2, 2048, 2048, dtype=torch.float64))
    # MPS cannot hold float64, so the device branch is what keeps CUDA, ROCm
    # and NPU tensors on torch's own FP64 solver.
    assert not fp64_cholesky_supported(torch.zeros(2048, 2048, dtype=torch.float64, device="meta"))


@requires_metal
def test_fp64_cholesky_raises_on_a_singular_input():
    # A non-positive-definite operand must surface torch's own error, not a
    # factor full of NaNs.
    matrix = -_damped(2048)
    with pytest.raises(Exception):
        fp64_cholesky(matrix)


@requires_metal
def test_disabled_switch_leaves_the_mlx_path_off():
    configure_kernel(KernelConfig(metal_linalg=False))
    try:
        assert not fp64_cholesky_supported(_damped(2048))
    finally:
        configure_kernel(None)


@requires_metal
@pytest.mark.parametrize("n", [2048, 3072])
def test_fp64_cholesky_is_not_slower_than_torch(n):
    matrix = _damped(n)
    native = _time(lambda: torch.linalg.cholesky(matrix))
    metal = _time(lambda: fp64_cholesky(matrix))
    speedup = native / metal

    # Product gate: never slower than torch.
    assert speedup >= 1.0, (
        f"n={n}: MLX {metal * 1e3:.2f} ms vs torch {native * 1e3:.2f} ms ({speedup:.2f}x); must not be slower"
    )
    # 25% target, with the shared tolerance for a loaded host.
    assert speedup >= 1.25 * SPEED_TOLERANCE, (
        f"n={n}: {speedup:.2f}x, need >= 1.25x (target) within tolerance {SPEED_TOLERANCE}"
    )


@requires_metal
def test_yaqa_block_feedback_uses_the_fp64_kernel():
    from gptqmodel.quantization.cptc_yaqa import _cholesky

    matrix = _damped(2048)
    assert fp64_cholesky_supported(matrix)
    assert rel(_cholesky(matrix), torch.linalg.cholesky(matrix)) < 1e-13

    configure_kernel(KernelConfig(metal_linalg=False))
    try:
        assert torch.equal(_cholesky(matrix), torch.linalg.cholesky(matrix))
    finally:
        configure_kernel(None)
