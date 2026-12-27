# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and performance tests for the Metal pseudoinverse kernel."""

from __future__ import annotations

import time

import pytest
import torch

from gptqmodel_torch.linalg.pinv import (
    SUPPORTED_SHAPES,
    pinv,
    pinv_supported,
)
from tests.metal_linalg_helpers import requires_metal


def _rel(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual = actual.detach().cpu().double()
    expected = expected.detach().cpu().double()
    return float((actual - expected).norm() / expected.norm())


def _best_ms(fn, *, warmup: int = 5, repeats: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.mps.synchronize()
        best = min(best, time.perf_counter() - start)
    return best * 1e3


@requires_metal
@pytest.mark.parametrize("shape", sorted(SUPPORTED_SHAPES))
def test_pinv_matches_torch_and_float64(shape):
    torch.manual_seed(sum(shape))
    matrix = torch.randn(*shape, device="mps", dtype=torch.float32)

    actual = pinv(matrix)
    expected = torch.linalg.pinv(matrix)
    oracle = torch.linalg.pinv(
        matrix.detach().cpu().double(),
        rtol=max(shape) * torch.finfo(torch.float32).eps,
    )

    assert _rel(actual, expected) < 1e-4
    assert _rel(actual, oracle) < 1e-4

    # Moore-Penrose identities, in the caller's fp32 arithmetic.
    residual = (matrix @ actual @ matrix - matrix).norm() / matrix.norm()
    plus_residual = (actual @ matrix @ actual - actual).norm() / actual.norm()
    assert residual.item() < 1e-4
    assert plus_residual.item() < 1e-4


@requires_metal
@pytest.mark.parametrize("shape", [(64, 64), (128, 64), (64, 192)])
def test_pinv_rank_deficient(shape):
    rows, cols = shape
    rank = min(32, rows, cols)
    torch.manual_seed(rows * cols)
    left = torch.randn(rows, rank, device="mps")
    right = torch.randn(rank, cols, device="mps")
    matrix = left @ right

    actual = pinv(matrix)
    expected = torch.linalg.pinv(matrix)
    assert _rel(actual, expected) < 1e-4
    assert ((matrix @ actual @ matrix - matrix).norm() / matrix.norm()).item() < 1e-4
    assert ((actual @ matrix @ actual - actual).norm() / actual.norm()).item() < 1e-4


@requires_metal
def test_pinv_hermitian_and_custom_cutoff():
    torch.manual_seed(7)
    base = torch.randn(64, 64, device="mps")
    matrix = base + base.T
    assert pinv_supported(matrix, hermitian=True)
    actual = pinv(matrix, hermitian=True)
    expected = torch.linalg.pinv(matrix, hermitian=True)
    assert _rel(actual, expected) < 1e-4

    torch.manual_seed(8)
    general = torch.randn(64, 64, device="mps")
    for rtol, atol in ((1e-2, None), (None, 1e-1), (1e-3, 1e-2)):
        actual = pinv(general, rtol=rtol, atol=atol)
        expected = torch.linalg.pinv(general, rtol=rtol, atol=atol)
        assert _rel(actual, expected) < 1e-4


@requires_metal
def test_pinv_does_not_mutate_input():
    torch.manual_seed(9)
    matrix = torch.randn(128, 64, device="mps")
    before = matrix.clone()
    pinv(matrix)
    torch.mps.synchronize()
    assert torch.equal(matrix, before)


@requires_metal
def test_pinv_rejects_outside_envelope():
    assert not pinv_supported(torch.randn(128, 128, device="mps"))
    assert not pinv_supported(torch.randn(64, 64))
    assert not pinv_supported(torch.randn(64, 80, device="mps"))
    with pytest.raises(ValueError):
        pinv(torch.randn(128, 128, device="mps"))


@requires_metal
@pytest.mark.parametrize("shape", [(64, 64), (128, 64)])
def test_pinv_beats_torch_on_documented_shape(shape):
    torch.manual_seed(sum(shape))
    matrix = torch.randn(*shape, device="mps")

    metal_ms = _best_ms(lambda: pinv(matrix))
    torch_ms = _best_ms(lambda: torch.linalg.pinv(matrix))
    speedup = torch_ms / metal_ms
    assert speedup >= 1.0, (
        f"Metal pinv {shape} was {speedup:.2f}x torch "
        f"({metal_ms:.3f} ms vs {torch_ms:.3f} ms)"
    )


@requires_metal
def test_pinv_meets_25pct_target_on_128x64():
    """The fused kernel must be at least 25% faster than the 1.332 ms baseline."""

    torch.manual_seed(2026)
    matrix = torch.randn(128, 64, device="mps")

    metal_ms = _best_ms(lambda: pinv(matrix), warmup=8, repeats=25)
    torch_ms = _best_ms(lambda: torch.linalg.pinv(matrix), warmup=8, repeats=25)

    # 25% faster than the pre-optimization 1.332 ms baseline.
    target_ms = 1.332 * 0.75
    assert metal_ms <= target_ms, (
        f"Metal pinv 128x64 was {metal_ms:.3f} ms, target <= {target_ms:.3f} ms "
        f"(torch {torch_ms:.3f} ms)"
    )
    assert torch_ms / metal_ms >= 1.5, (
        f"Metal pinv 128x64 was {torch_ms / metal_ms:.2f}x torch "
        f"({metal_ms:.3f} ms vs {torch_ms:.3f} ms)"
    )
