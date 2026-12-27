# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and performance tests for the Metal QR factorization."""

import time

import pytest
import torch

from gptqmodel_torch.linalg.qr import qr, qr_householder, qr_supported
from tests.metal_linalg_helpers import SPEED_TOLERANCE, rel, requires_metal


def _mps(m: int, n: int, *, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(m, n, generator=generator).to(device="mps", dtype=torch.float32)


def _align_signs(q, r):
    """Return the equivalent QR pair whose R diagonal is non-negative."""

    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1
    return q * signs, r * signs[:, None]


def _benchmark(call, *, warmup: int = 3, iters: int = 7) -> float:
    """Best-of-N wall time in seconds, with MPS synchronisation."""

    for _ in range(warmup):
        call()
    torch.mps.synchronize()
    best = float("inf")
    for _ in range(iters):
        start = time.perf_counter()
        call()
        torch.mps.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


@requires_metal
@pytest.mark.parametrize(
    ("m", "n"),
    [(2048, 64), (4096, 64), (2048, 128), (4096, 128), (4096, 192), (4096, 256)],
)
def test_qr_matches_float64_oracle(m, n):
    matrix = _mps(m, n)
    q, r = qr(matrix)

    assert q.device.type == "mps"
    assert q.dtype is torch.float32
    assert r.dtype is torch.float32
    assert q.shape == (m, n)
    assert r.shape == (n, n)

    # R is exactly upper triangular with the positive diagonal Cholesky-QR
    # produces, and Q has orthonormal columns to FP32 accuracy.
    assert torch.count_nonzero(torch.tril(r.cpu(), diagonal=-1)) == 0
    assert torch.all(torch.diag(r.cpu()) > 0)
    q64 = q.cpu().double()
    r64 = r.cpu().double()
    identity = torch.eye(n, dtype=torch.float64)
    assert torch.linalg.norm(q64.T @ q64 - identity) < 5e-5

    # Compare with the float64 torch oracle up to the QR sign convention.
    reference = matrix.cpu().double()
    q_ref, r_ref = torch.linalg.qr(reference)
    q_ref, r_ref = _align_signs(q_ref, r_ref)
    assert rel(q64, q_ref) < 1e-5
    assert rel(r64, r_ref) < 1e-5
    assert rel(q64 @ r64, reference) < 1e-6


@requires_metal
def test_qr_does_not_mutate_input():
    matrix = _mps(4096, 128, seed=3)
    before = matrix.clone()
    qr(matrix)
    assert torch.equal(matrix, before)


@requires_metal
def test_supported_envelope():
    good = _mps(4096, 128)
    assert qr_supported(good)
    assert qr_supported(good, mode="reduced")

    # Below the measured row threshold.
    assert not qr_supported(_mps(1024, 128))
    # n == 256 needs the larger measured row threshold.
    assert not qr_supported(_mps(2048, 256))
    assert qr_supported(_mps(4096, 256))
    # Column count below the kernel's minimum.
    assert not qr_supported(_mps(4096, 32))
    # CPU, wrong dtype, batched and complete mode are not claimed.
    assert not qr_supported(torch.randn(4096, 128))
    assert not qr_supported(good.half())
    assert not qr_supported(torch.randn(2, 4096, 128, device="mps"))
    assert not qr_supported(good, mode="complete")


@requires_metal
def test_public_op_rejects_unsupported_operands():
    with pytest.raises(ValueError):
        qr(_mps(1024, 128))
    with pytest.raises(ValueError):
        qr(_mps(4096, 128), mode="complete")


@requires_metal
@pytest.mark.parametrize(("m", "n"), [(256, 64), (512, 128)])
def test_blocked_householder_reference_matches_float64(m, n):
    matrix = _mps(m, n, seed=11)
    q, r = qr_householder(matrix)

    q64 = q.cpu().double()
    r64 = r.cpu().double()
    reference = matrix.cpu().double()
    identity = torch.eye(n, dtype=torch.float64)
    assert torch.linalg.norm(q64.T @ q64 - identity) < 1e-5
    assert torch.count_nonzero(torch.tril(r64, diagonal=-1)) == 0
    assert rel(q64 @ r64, reference) < 1e-5


@requires_metal
def test_qr_beats_torch_on_documented_tall_skinny_shape():
    # 4096 x 128 is a measured ~9x win: Cholesky-QR turns the factorization
    # into two large exact-FP32 GEMMs plus a tiny CPU-stream Cholesky/triangular
    # solve, while torch's Householder path is still launch/panel bound.  The
    # gate is the 25%-faster-than-baseline target: the previous 4.11x baseline
    # implies a 5.14x floor against torch.
    matrix = _mps(4096, 128, seed=5)
    metal_seconds = _benchmark(lambda: qr(matrix))
    torch_seconds = _benchmark(lambda: torch.linalg.qr(matrix))
    speedup = torch_seconds / metal_seconds
    assert speedup >= 5.14 * SPEED_TOLERANCE, (
        f"Metal QR must beat the 25%-faster-than-baseline target (5.14x) on "
        f"4096x128; measured {metal_seconds * 1e3:.3f} ms vs "
        f"{torch_seconds * 1e3:.3f} ms ({speedup:.2f}x)"
    )
