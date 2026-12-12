# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and speed tests for the MLX Cholesky factorization."""

import time

import pytest
import torch

from gptqmodel_torch.linalg.cholesky import (
    cholesky,
    cholesky_ex,
    cholesky_supported,
)
from tests.metal_linalg_helpers import SPEED_TOLERANCE, rel, requires_metal, spd


def _mps(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.to(device="mps", dtype=torch.float32)


@requires_metal
@pytest.mark.parametrize("n", [64, 96, 128, 192, 256, 512])
def test_cholesky_matches_float64_oracle(n):
    reference = spd(n)
    matrix = _mps(reference)
    factor = cholesky(matrix)

    assert factor.device.type == "mps"
    assert factor.dtype is torch.float32
    assert factor.shape == (n, n)

    expected = torch.linalg.cholesky(reference)
    assert rel(factor, expected) < 1e-5
    # The factor is genuinely lower triangular and reconstructs the input.
    assert torch.count_nonzero(torch.triu(factor.cpu(), diagonal=1)) == 0
    assert rel(factor.cpu() @ factor.cpu().mT, reference.float()) < 1e-5


@requires_metal
@pytest.mark.parametrize("n", [64, 96, 128, 256])
def test_cholesky_upper_matches_torch(n):
    reference = spd(n, seed=n)
    matrix = _mps(reference)
    upper = cholesky(matrix, upper=True)

    expected = torch.linalg.cholesky(reference, upper=True)
    assert rel(upper, expected) < 1e-5
    assert torch.count_nonzero(torch.tril(upper.cpu(), diagonal=-1)) == 0


@requires_metal
def test_cholesky_ex_success_info_is_zero():
    matrix = _mps(spd(128, seed=7))
    factor, info = cholesky_ex(matrix)

    assert info.shape == torch.Size([])
    assert info.dtype is torch.int32
    assert info.device == matrix.device
    assert int(info.item()) == 0
    assert rel(factor, torch.linalg.cholesky(spd(128, seed=7))) < 1e-5


@requires_metal
@pytest.mark.parametrize("n", [64, 96, 128])
@pytest.mark.parametrize("bad", [0, 5, 63])
def test_cholesky_ex_reports_leading_minor_without_raising(n, bad):
    if bad >= n:
        pytest.skip("bad index outside this dimension")
    matrix = torch.eye(n)
    matrix[bad, bad] = -1.0
    expected_info = int(torch.linalg.cholesky_ex(matrix)[1])

    factor, info = cholesky_ex(_mps(matrix))
    assert int(info.item()) == expected_info
    # check_errors=False must never raise, even though the factor is unusable.
    assert factor.shape == (n, n)


@requires_metal
def test_cholesky_ex_reports_indefinite_leading_minor():
    matrix = torch.eye(64)
    matrix[0, 1] = matrix[1, 0] = 2.0
    expected_info = int(torch.linalg.cholesky_ex(matrix)[1])
    assert expected_info == 2

    _, info = cholesky_ex(_mps(matrix))
    assert int(info.item()) == expected_info


@requires_metal
def test_cholesky_raises_on_non_positive_definite():
    matrix = torch.eye(64)
    matrix[3, 3] = -1.0
    with pytest.raises(torch.linalg.LinAlgError):
        cholesky(_mps(matrix))
    with pytest.raises(torch.linalg.LinAlgError):
        cholesky_ex(_mps(matrix), check_errors=True)


@requires_metal
def test_cholesky_does_not_mutate_input():
    matrix = _mps(spd(128, seed=3))
    before = matrix.clone()
    cholesky(matrix)
    assert torch.equal(matrix, before)


@requires_metal
def test_supported_envelope():
    good = _mps(spd(64))
    assert cholesky_supported(good)
    assert cholesky_supported(good, upper=True)

    assert not cholesky_supported(_mps(spd(32)))
    assert not cholesky_supported(_mps(spd(48)))
    # The measured winner stops at 1536; 1568 is still a multiple of 32 but
    # the CPU stream no longer beats torch MPS there.
    assert not cholesky_supported(_mps(spd(1568)))
    assert not cholesky_supported(torch.randn(64, 64))
    assert not cholesky_supported(torch.randn(64, 64).double())
    assert not cholesky_supported(torch.randn(64, 65, device="mps"))
    assert not cholesky_supported(torch.randn(2, 64, 64, device="mps"))


@requires_metal
def test_public_ops_reject_unsupported_operands():
    matrix = torch.randn(64, 64)
    with pytest.raises(ValueError):
        cholesky(matrix)
    with pytest.raises(ValueError):
        cholesky_ex(matrix)


def _best_of(function, *, warmup: int = 10, repeat: int = 40) -> float:
    """Fastest wall time of ``repeat`` synchronized calls after warmup."""

    for _ in range(warmup):
        function()
    torch.mps.synchronize()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        function()
        torch.mps.synchronize()
        times.append(time.perf_counter() - start)
    return min(times)


@requires_metal
@pytest.mark.parametrize("n", [128, 512])
def test_cholesky_beats_torch_mps(n):
    """The documented winning shapes must reach >= 1.0x native torch MPS.

    Measured on Apple M-series / MLX 0.32: ~8.5x at n=128 and ~4.9x at
    n=512.  Best-of-N is used so scheduler noise cannot hide a regression.
    """

    reference = spd(n).float()
    matrix = reference.to(device="mps")
    expected = torch.linalg.cholesky(reference)
    torch.mps.synchronize()

    native = _best_of(lambda: torch.linalg.cholesky(matrix))
    metal = _best_of(lambda: cholesky(matrix))

    assert metal <= native, (
        f"n={n}: MLX cholesky {metal * 1e3:.3f} ms is not faster than "
        f"torch MPS {native * 1e3:.3f} ms ({native / metal:.2f}x)"
    )
    # Keep the timing honest: the path under test must still be the oracle.
    assert rel(cholesky(matrix), expected) < 1e-5


@requires_metal
def test_cholesky_512_speedup_at_least_25_percent():
    """The documented 512x512 case must beat torch MPS by >= 4.70x.

    The optimized path skips the ``cholesky_ex`` info probe (no ``.tolist()``
    host round-trip) and reads the validity diagonal from the zero-copy CPU
    view, taking the 512x512 kernel from ~0.20 ms to ~0.14 ms.

    Best-of-N on both arms keeps the ratio a property of the kernels rather
    than of scheduler noise; the higher repeat count absorbs the occasional
    slow MLX CPU-stream call on a busy host.
    """

    n = 512
    reference = spd(n).float()
    matrix = reference.to(device="mps")
    expected = torch.linalg.cholesky(reference)
    torch.mps.synchronize()

    # Parity first, so a fast-but-wrong path can never satisfy the speed gate.
    assert rel(cholesky(matrix), expected) < 1e-5

    # Take the best over several short rounds.  A single round can land inside
    # a transient CPU-scheduler stall (especially while other tests run); the
    # minimum across rounds is the kernel's real best time, which is what the
    # >= 4.70x gate is about.
    native = float("inf")
    metal = float("inf")
    for _ in range(3):
        native = min(native, _best_of(lambda: torch.linalg.cholesky(matrix), warmup=10, repeat=60))
        metal = min(metal, _best_of(lambda: cholesky(matrix), warmup=10, repeat=60))
    speedup = native / metal

    assert speedup >= 4.70 * SPEED_TOLERANCE, (
        f"n={n}: MLX cholesky {metal * 1e3:.3f} ms is only {speedup:.2f}x "
        f"torch MPS {native * 1e3:.3f} ms; need >= 4.70x"
    )
