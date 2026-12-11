# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and performance tests for the fused Metal ``solve_ex`` kernel."""

from __future__ import annotations

import time

import pytest
import torch

from gptqmodel_torch.linalg.solve_ex import solve_ex, solve_ex_supported
from tests.metal_linalg_helpers import SPEED_TOLERANCE, rel, requires_metal


N = 64


def _system(batch: int, columns: int, *, left: bool = True, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(batch, N, N, generator=generator).to("mps")
    a = a + N * torch.eye(N, device="mps")
    if left:
        b = torch.randn(batch, N, columns, generator=generator).to("mps")
    else:
        b = torch.randn(batch, columns, N, generator=generator).to("mps")
    return a, b


@requires_metal
@pytest.mark.parametrize(
    ("batch", "columns", "left"),
    [(1, 1, True), (4, 4, True), (16, 8, True), (4, 8, False), (1, 3, False)],
)
def test_solution_and_info_match_torch(batch, columns, left):
    a, b = _system(batch, columns, left=left, seed=batch * 10 + columns)
    assert solve_ex_supported(a, b, left=left)

    actual, info = solve_ex(a, b, left=left)
    expected, expected_info = torch.linalg.solve_ex(a, b, left=left)
    torch.mps.synchronize()

    assert actual.dtype is torch.float32
    assert actual.device == a.device
    assert actual.shape == expected.shape
    assert rel(actual, expected) < 1e-5
    assert info.dtype is torch.int32
    assert info.shape == expected_info.shape
    assert torch.equal(info, expected_info)
    assert torch.equal(info, torch.zeros_like(info))


@requires_metal
def test_singular_info_and_check_errors():
    a, b = _system(2, 2, seed=7)
    a = a.clone()
    a[:, :, 3] = 0.0  # the third pivot column is exactly zero

    actual, info = solve_ex(a, b)  # must not raise
    expected, expected_info = torch.linalg.solve_ex(a, b)
    torch.mps.synchronize()
    assert torch.equal(info, expected_info)
    assert torch.equal(info, torch.full_like(info, 4))

    with pytest.raises(torch.linalg.LinAlgError):
        solve_ex(a, b, check_errors=True)


@requires_metal
@pytest.mark.parametrize("left", [True, False])
def test_pivoted_system_matches_torch(left):
    """A tiny leading pivot forces a real row interchange at step 0."""

    generator = torch.Generator().manual_seed(5)
    a = torch.randn(2, N, N, generator=generator).to("mps") + 8 * torch.eye(N, device="mps")
    a[:, 0, 0] = 1e-3
    if left:
        b = torch.randn(2, N, 4, generator=generator).to("mps")
    else:
        b = torch.randn(2, 4, N, generator=generator).to("mps")

    actual, info = solve_ex(a, b, left=left)
    expected, expected_info = torch.linalg.solve_ex(a, b, left=left)
    torch.mps.synchronize()

    assert torch.equal(info, expected_info)
    assert rel(actual, expected) < 1e-4
    residual = a @ actual - b if left else actual @ a - b
    assert (residual.norm() / (a.norm() * actual.norm())).item() < 1e-5


@requires_metal
def test_inputs_are_not_mutated():
    a, b = _system(4, 4, seed=11)
    a_copy = a.clone()
    b_copy = b.clone()
    solve_ex(a, b)
    torch.mps.synchronize()
    assert torch.equal(a, a_copy)
    assert torch.equal(b, b_copy)


@requires_metal
def test_supported_envelope_is_narrow():
    a, b = _system(1, 4)
    assert solve_ex_supported(a, b)

    assert not solve_ex_supported(a[0, :32, :32], b[0, :32, :4])
    assert not solve_ex_supported(torch.randn(128, 128, device="mps"), torch.randn(128, 4, device="mps"))
    assert not solve_ex_supported(a, torch.randn(1, N, 9, device="mps"))
    assert not solve_ex_supported(a, b.half())
    assert not solve_ex_supported(a.half(), b.half())
    assert not solve_ex_supported(a.cpu(), b.cpu())
    # A broadcast batch needs a materialized copy, so it stays on torch.
    assert not solve_ex_supported(a.expand(4, N, N), torch.randn(4, N, 4, device="mps"))
    # More than MAX_BATCH matrices.
    big_a, big_b = _system(17, 1)
    assert not solve_ex_supported(big_a, big_b)
    # Autograd is not wired through the detached Metal path.
    assert not solve_ex_supported(a.clone().requires_grad_(True), b)


@requires_metal
def test_outside_envelope_raises():
    with pytest.raises(ValueError):
        solve_ex(torch.randn(128, 128, device="mps"), torch.randn(128, 4, device="mps"))


def _best_of_pair(fn_a, fn_b, reps: int) -> tuple[float, float]:
    """Interleave two timed arms so GPU state cannot bias one of them."""

    best_a = best_b = float("inf")
    for _ in range(reps):
        start = time.perf_counter()
        fn_a()
        torch.mps.synchronize()
        best_a = min(best_a, time.perf_counter() - start)
        start = time.perf_counter()
        fn_b()
        torch.mps.synchronize()
        best_b = min(best_b, time.perf_counter() - start)
    return best_a, best_b


@requires_metal
def test_metal_solve_ex_beats_torch():
    """The documented 64x64, k=8 shape must clear the 1.51x target."""

    batch, columns = 1, 8
    a, b = _system(batch, columns, seed=23)
    assert solve_ex_supported(a, b)

    # Parity first: a speed number is meaningless without it.
    actual, _ = solve_ex(a, b)
    expected, _ = torch.linalg.solve_ex(a, b)
    torch.mps.synchronize()
    assert rel(actual, expected) < 1e-5

    for _ in range(5):
        torch.linalg.solve_ex(a, b)
        solve_ex(a, b)
    torch.mps.synchronize()

    torch_best, metal_best = _best_of_pair(
        lambda: torch.linalg.solve_ex(a, b),
        lambda: solve_ex(a, b),
        50,
    )
    speedup = torch_best / metal_best
    assert speedup >= 1.51 * SPEED_TOLERANCE, (
        f"Metal solve_ex {metal_best * 1e3:.3f} ms vs torch "
        f"{torch_best * 1e3:.3f} ms ({speedup:.2f}x); target is 1.51x"
    )
