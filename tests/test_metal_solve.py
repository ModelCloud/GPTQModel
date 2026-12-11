# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and performance-gate tests for the JIT Metal ``solve`` kernel.

``solve_supported`` is enabled only for the fused 64x64, ``k <= 8``,
``batch <= 16`` envelope where the kernel beats ``torch.linalg.solve``.  The
parity tests for larger shapes call the private ``_solve_metal`` entry point
directly, and the gate test pins the larger-shape opt-out.
"""

import time

import pytest
import torch

from gptqmodel_torch.linalg.solve import _solve_metal, solve, solve_supported
from tests.metal_linalg_helpers import requires_metal


def _well_conditioned(n: int, *, batch=None, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    shape = (n, n) if batch is None else (batch, n, n)
    a = torch.randn(*shape, generator=generator)
    eye = torch.eye(n)
    return a @ a.transpose(-1, -2) + n * eye


@requires_metal
@pytest.mark.parametrize(("n", "k"), [(64, 1), (64, 4), (96, 3), (128, 2)])
def test_solve_fused_matches_float64(n, k):
    a = _well_conditioned(n)
    b = torch.randn(n, k, generator=torch.Generator().manual_seed(n + k))
    actual = _solve_metal(a, b)
    expected = torch.linalg.solve(a.double(), b.double()).float()
    assert actual.shape == b.shape
    assert actual.dtype is torch.float32
    assert torch.linalg.norm(actual - expected) / torch.linalg.norm(expected) < 1e-5


@requires_metal
@pytest.mark.parametrize(("n", "k"), [(192, 1), (256, 2)])
def test_solve_blocked_matches_float64(n, k):
    a = _well_conditioned(n, seed=n)
    b = torch.randn(n, k, generator=torch.Generator().manual_seed(n))
    actual = _solve_metal(a, b)
    expected = torch.linalg.solve(a.double(), b.double()).float()
    assert torch.linalg.norm(actual - expected) / torch.linalg.norm(expected) < 1e-5


@requires_metal
def test_solve_matches_torch_linalg_solve():
    a = _well_conditioned(128, seed=7)
    b = torch.randn(128, 8, generator=torch.Generator().manual_seed(7))
    actual = _solve_metal(a, b)
    expected = torch.linalg.solve(a, b)
    assert torch.linalg.norm(actual - expected) / torch.linalg.norm(expected) < 1e-5


@requires_metal
def test_solve_batched_matches_float64():
    a = _well_conditioned(64, batch=3, seed=11)
    b = torch.randn(3, 64, 5, generator=torch.Generator().manual_seed(11))
    actual = _solve_metal(a, b)
    expected = torch.linalg.solve(a.double(), b.double()).float()
    assert actual.shape == b.shape
    assert torch.linalg.norm(actual - expected) / torch.linalg.norm(expected) < 1e-5


@requires_metal
def test_solve_does_not_mutate_inputs():
    a = _well_conditioned(64)
    b = torch.randn(64, 4, generator=torch.Generator().manual_seed(3))
    a_copy, b_copy = a.clone(), b.clone()
    _solve_metal(a, b)
    assert torch.equal(a, a_copy)
    assert torch.equal(b, b_copy)


@requires_metal
def test_solve_preserves_mps_device_and_dtype():
    a = _well_conditioned(64).to("mps")
    b = torch.randn(64, 2, device="mps")
    actual = _solve_metal(a, b)
    assert actual.device == b.device
    assert actual.dtype is torch.float32
    expected = torch.linalg.solve(a, b)
    assert (actual - expected).norm() / expected.norm() < 1e-5


def test_solve_supported_narrow_envelope():
    a = _well_conditioned(64)
    b = torch.randn(64, 1)
    assert solve_supported(a, b) is False
    with pytest.raises(ValueError):
        solve(a, b)


@requires_metal
def test_solve_enabled_for_fused_64x64_envelope():
    a = _well_conditioned(64).to("mps")
    b = torch.randn(64, 8, device="mps")
    assert solve_supported(a, b) is True
    assert solve_supported(a, b, left=False) is False
    actual = solve(a, b)
    expected = torch.linalg.solve(a, b)
    torch.mps.synchronize()
    assert actual.shape == expected.shape
    assert actual.dtype is torch.float32
    assert torch.linalg.norm(actual - expected) / torch.linalg.norm(expected) < 1e-5

    # Outside the fused envelope the predicate stays off.
    assert solve_supported(a, torch.randn(64, 9, device="mps")) is False
    assert solve_supported(_well_conditioned(64, batch=17).to("mps"), torch.randn(17, 64, 1, device="mps")) is False
    assert solve_supported(_well_conditioned(128).to("mps"), torch.randn(128, 8, device="mps")) is False


@requires_metal
def test_solve_large_shape_gate_stays_on_torch():
    """The general blocked path is slower, so the predicate stays False."""

    n, k, batch = 128, 8, 4
    a = _well_conditioning_metal(n, batch)
    b = torch.randn(batch, n, k, device="mps")

    def best(fn, reps=7):
        fn()
        torch.mps.synchronize()
        samples = []
        for _ in range(reps):
            start = time.perf_counter()
            fn()
            torch.mps.synchronize()
            samples.append(time.perf_counter() - start)
        return min(samples)

    metal = best(lambda: _solve_metal(a, b))
    torch_time = best(lambda: torch.linalg.solve(a, b))
    ratio = torch_time / metal
    print(f"metal={metal * 1e3:.3f}ms torch={torch_time * 1e3:.3f}ms speedup={ratio:.2f}x")
    assert solve_supported(a, b) is False
    assert ratio < 1.0


def _well_conditioning_metal(n: int, batch: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(13)
    a = torch.randn(batch, n, n, generator=generator).to("mps")
    return a @ a.transpose(-1, -2) + n * torch.eye(n, device="mps")
