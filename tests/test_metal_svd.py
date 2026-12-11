# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and performance tests for the Metal one-sided Jacobi SVD."""

import time

import pytest
import torch

from gptqmodel_torch.linalg.svd import svd, svd_supported
from tests.metal_linalg_helpers import SPEED_TOLERANCE, rel, requires_metal


def _mps(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.to(device="mps", dtype=torch.float32)


def _best_of(fn, *, warmup: int = 5, iters: int = 15) -> float:
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    best = float("inf")
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        torch.mps.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


@requires_metal
@pytest.mark.parametrize(("m", "n"), [(64, 64), (96, 64), (128, 64)])
def test_svd_matches_float64_oracle(m, n):
    torch.manual_seed(m * 1000 + n)
    reference = torch.randn(m, n, dtype=torch.float64)
    matrix = _mps(reference)

    u, s, vh = svd(matrix, full_matrices=False)

    assert u.device.type == "mps"
    assert s.device.type == "mps"
    assert vh.device.type == "mps"
    assert u.dtype is torch.float32
    assert s.dtype is torch.float32
    assert vh.dtype is torch.float32
    assert u.shape == (m, n)
    assert s.shape == (n,)
    assert vh.shape == (n, n)

    # Reconstruction: A ~= U diag(S) Vh.
    recon = u.cpu() @ torch.diag(s.cpu()) @ vh.cpu()
    assert rel(recon, reference.float()) < 1e-4

    # Orthonormality of the thin factors.
    assert rel(u.cpu().mT @ u.cpu(), torch.eye(n)) < 1e-4
    assert rel(vh.cpu() @ vh.cpu().mT, torch.eye(n)) < 1e-4

    # Singular values sorted descending and matching the float64 oracle.
    assert torch.all(s[:-1] >= s[1:])
    expected = torch.linalg.svd(reference, full_matrices=False)[1].float()
    assert rel(s.cpu(), expected) < 1e-4


@requires_metal
def test_svd_does_not_mutate_input():
    matrix = _mps(torch.randn(128, 64))
    before = matrix.clone()
    svd(matrix, full_matrices=False)
    assert torch.equal(matrix, before)


@requires_metal
def test_supported_envelope():
    good = _mps(torch.randn(64, 64))
    assert svd_supported(good, full_matrices=False)
    assert svd_supported(_mps(torch.randn(96, 64)), full_matrices=False)
    assert svd_supported(_mps(torch.randn(128, 64)), full_matrices=False)

    # Only the thin factorization is implemented.
    assert not svd_supported(good, full_matrices=True)
    assert not svd_supported(good)

    # Outside the staged envelope.
    assert not svd_supported(_mps(torch.randn(32, 32)), full_matrices=False)
    assert not svd_supported(_mps(torch.randn(128, 128)), full_matrices=False)
    assert not svd_supported(_mps(torch.randn(64, 32)), full_matrices=False)
    assert not svd_supported(_mps(torch.randn(160, 64)), full_matrices=False)
    assert not svd_supported(torch.randn(64, 64), full_matrices=False)
    assert not svd_supported(torch.randn(2, 64, 64, device="mps"), full_matrices=False)


@requires_metal
def test_public_op_rejects_unsupported_operands():
    with pytest.raises(ValueError):
        svd(torch.randn(64, 64), full_matrices=False)
    with pytest.raises(ValueError):
        svd(_mps(torch.randn(128, 128)), full_matrices=False)
    with pytest.raises(ValueError):
        svd(_mps(torch.randn(64, 64)), full_matrices=True)


@requires_metal
def test_svd_is_faster_than_torch_on_small_square():
    torch.manual_seed(1234)
    matrix = _mps(torch.randn(64, 64))

    ours = _best_of(lambda: svd(matrix, full_matrices=False))
    native = _best_of(lambda: torch.linalg.svd(matrix, full_matrices=False))

    assert native / ours >= 1.0, f"Metal SVD {ours * 1e3:.3f} ms vs torch {native * 1e3:.3f} ms"


@requires_metal
def test_svd_meets_speedup_target_on_small_square():
    """The optimized 64x64 kernel must beat the pre-optimization 1.25x path."""

    torch.manual_seed(4321)
    matrix = _mps(torch.randn(64, 64))

    ours = _best_of(lambda: svd(matrix, full_matrices=False), warmup=8, iters=25)
    native = _best_of(lambda: torch.linalg.svd(matrix, full_matrices=False), warmup=8, iters=25)

    speedup = native / ours
    assert speedup >= 1.56 * SPEED_TOLERANCE, (
        f"Metal SVD {ours * 1e3:.3f} ms vs torch {native * 1e3:.3f} ms "
        f"({speedup:.2f}x, target >= 1.56x)"
    )
