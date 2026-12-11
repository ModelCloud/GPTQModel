# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and speed tests for the blocked Metal triangular solve."""

import time

import pytest
import torch

from gptqmodel_torch.linalg.solve_triangular import (
    solve_triangular,
    solve_triangular_supported,
)
from tests.metal_linalg_helpers import SPEED_TOLERANCE, rel, requires_metal


def factor(n, *, upper=False, unit=False, batch=(), seed=0):
    """A well-conditioned triangular factor, so parity is about the solve."""

    generator = torch.Generator().manual_seed(seed)
    shape = tuple(batch) + (n, n)
    dense = torch.randn(shape, generator=generator)
    tri = (torch.triu(dense) if upper else torch.tril(dense)) * 0.01
    diagonal = torch.diagonal(tri, dim1=-2, dim2=-1)
    if unit:
        diagonal.zero_()
    else:
        diagonal.copy_(1.5 + torch.rand(diagonal.shape, generator=generator))
    return tri.to("mps")


def torch_ref(a, b, *, upper, unit, left=True):
    return torch.linalg.solve_triangular(
        a, b, upper=upper, unitriangular=unit, left=left
    )


def _best_ms(fn, *, warmup=3, iters=10):
    """Best-of-N wall time with a device sync on both sides of the region."""

    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    best = float("inf")
    for _ in range(iters):
        torch.mps.synchronize()
        start = time.perf_counter()
        fn()
        torch.mps.synchronize()
        best = min(best, time.perf_counter() - start)
    return best * 1e3


@requires_metal
@pytest.mark.parametrize("n", [256, 512])
@pytest.mark.parametrize(("k", "batch"), [(64, 16), (1024, 1)])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("unit", [False, True])
def test_matches_float64_oracle(n, k, batch, upper, unit):
    a = factor(n, upper=upper, unit=unit, batch=(batch,), seed=n + k)
    b = torch.randn(batch, n, k, device="mps")

    actual = solve_triangular(a, b, upper=upper, unitriangular=unit)
    expected = torch_ref(
        a.cpu().double(), b.cpu().double(), upper=upper, unit=unit
    ).float()

    assert actual.shape == expected.shape
    assert rel(actual, expected) < 1e-5


@requires_metal
@pytest.mark.parametrize("n", [256, 384, 512])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("unit", [False, True])
def test_matches_torch_float32(n, upper, unit):
    a = factor(n, upper=upper, unit=unit, batch=(8,), seed=n)
    b = torch.randn(8, n, 256, device="mps")

    actual = solve_triangular(a, b, upper=upper, unitriangular=unit)
    expected = torch_ref(a, b, upper=upper, unit=unit)

    assert rel(actual, expected) < 1e-5


@requires_metal
@pytest.mark.parametrize("upper", [False, True])
def test_batched_operands(upper):
    a = factor(256, upper=upper, batch=(2, 3), seed=7)
    b = torch.randn(2, 3, 256, 256, device="mps")

    assert solve_triangular_supported(a, b, upper=upper)
    actual = solve_triangular(a, b, upper=upper)
    expected = torch_ref(a, b, upper=upper, unit=False)

    assert actual.shape == (2, 3, 256, 256)
    assert rel(actual, expected) < 1e-5


@requires_metal
@pytest.mark.parametrize("upper", [False, True])
def test_left_false_matches_torch(upper):
    a = factor(256, upper=upper, seed=11)
    b = torch.randn(1024, 256, device="mps")

    assert solve_triangular_supported(a, b, upper=upper, left=False)
    actual = solve_triangular(a, b, upper=upper, left=False)
    expected = torch_ref(a, b, upper=upper, unit=False, left=False)

    assert actual.shape == (1024, 256)
    assert rel(actual, expected) < 1e-5


@requires_metal
def test_unitriangular_ignores_the_diagonal():
    a = factor(256, unit=True, seed=3)
    # A unit solve must not read these at all.
    a.diagonal().fill_(float("nan"))
    b = torch.randn(256, 1024, device="mps")

    actual = solve_triangular(a, b, unitriangular=True)
    expected = torch_ref(a, b, upper=False, unit=True)

    assert not torch.isnan(actual).any()
    assert rel(actual, expected) < 1e-5


@requires_metal
def test_inputs_are_not_mutated():
    a = factor(256, seed=5)
    b = torch.randn(256, 1024, device="mps")
    a_copy, b_copy = a.clone(), b.clone()

    solve_triangular(a, b)

    assert torch.equal(a, a_copy)
    assert torch.equal(b, b_copy)


@requires_metal
def test_supported_envelope():
    good = factor(256)
    wide = torch.randn(256, 1024, device="mps")
    assert solve_triangular_supported(good, wide)
    assert solve_triangular_supported(good, wide, unitriangular=True)
    assert solve_triangular_supported(good, torch.randn(1024, 256, device="mps"), left=False)

    # Size window.
    assert not solve_triangular_supported(factor(64), torch.randn(64, 1024, device="mps"))
    assert not solve_triangular_supported(factor(128), torch.randn(128, 1024, device="mps"))
    assert not solve_triangular_supported(factor(576), torch.randn(576, 1024, device="mps"))
    assert not solve_triangular_supported(factor(96), torch.randn(96, 1024, device="mps"))

    # Not enough RHS work for the launch overhead to pay back.
    assert not solve_triangular_supported(good, torch.randn(256, 4, device="mps"))
    assert not solve_triangular_supported(good, torch.randn(256, 64, device="mps"), left=False)

    # Dtype / device / layout / batch.
    assert not solve_triangular_supported(good.cpu().double(), wide.cpu().double())
    assert not solve_triangular_supported(good, wide.cpu().double())
    assert not solve_triangular_supported(good.cpu(), wide.cpu())
    assert not solve_triangular_supported(good, torch.randn(256, 2048, device="mps")[:, ::2])
    a2 = factor(256, batch=(2,), seed=9)
    assert not solve_triangular_supported(a2, torch.randn(3, 256, 1024, device="mps"))


@requires_metal
def test_outside_envelope_raises():
    a = factor(64)
    b = torch.randn(64, 1024, device="mps")
    with pytest.raises(ValueError):
        solve_triangular(a, b)


@requires_metal
def test_beats_native_torch_on_documented_shape():
    # Documented measured shape: n=256, k=1024, batch=8.  The perf branch
    # targets at least 6.36x over native torch here (<= 0.358 ms vs 2.275 ms).
    n, k, batch = 256, 1024, 8
    a = factor(n, batch=(batch,), seed=1)
    b = torch.randn(batch, n, k, device="mps")
    assert solve_triangular_supported(a, b)

    native = _best_ms(lambda: torch.linalg.solve_triangular(a, b, upper=False))
    metal = _best_ms(lambda: solve_triangular(a, b, upper=False))
    assert metal <= native, (
        f"Metal solve {metal:.3f} ms is slower than torch {native:.3f} ms"
    )
    speedup = native / metal
    assert speedup >= 6.36 * SPEED_TOLERANCE, (
        f"Metal solve {metal:.3f} ms is only {speedup:.2f}x faster than torch "
        f"{native:.3f} ms; the target is 6.36x (<= 0.358 ms)"
    )
