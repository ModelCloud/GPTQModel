import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel.eora.eora import eora_compute_lora


def _random_symmetric_with_spectrum(eigenvalues: torch.Tensor) -> torch.Tensor:
    """Build a symmetric matrix with the requested eigenvalue spectrum."""

    dim = eigenvalues.numel()
    Q, _ = torch.linalg.qr(torch.randn(dim, dim, dtype=torch.float64))
    return Q @ torch.diag(eigenvalues.to(dtype=torch.float64)) @ Q.T


@pytest.mark.parametrize("dim", [8, 16])
@pytest.mark.parametrize("rank", [2, 4])
def test_eora_compute_lora_clamps_negative_and_tiny_eigenvalues(dim, rank):
    """A covariance with negative/tiny eigenvalues must not produce Inf/NaN adapters."""

    torch.manual_seed(0)
    device = torch.device("cpu")

    # Construct a spectrum with clearly bad lower-tail values and one usable mode.
    eigenvalues = torch.zeros(dim, dtype=torch.float64)
    eigenvalues[-1] = 1.0
    eigenvalues[-2] = 1e-12
    eigenvalues[0] = -1e-8
    eigenvalues[1] = -1e-6

    eigen_scaling = _random_symmetric_with_spectrum(eigenvalues)
    w_wq_delta = torch.randn(8, dim, dtype=torch.float32, device=device)

    A, B = eora_compute_lora(
        w_wq_delta=w_wq_delta,
        name="test",
        eigen_scaling_diag_matrix=eigen_scaling,
        rank=rank,
        dtype=torch.float16,
        device=device,
    )

    assert A.shape == (rank, dim)
    assert B.shape == (8, rank)
    assert torch.isfinite(A).all()
    assert torch.isfinite(B).all()
    assert torch.isfinite(B @ A).all()


def test_eora_compute_lora_handles_all_negative_eigenvalues():
    """A pathological negative-definite covariance must not crash or return non-finite values."""

    torch.manual_seed(0)
    device = torch.device("cpu")
    dim = 8
    rank = 4

    eigenvalues = -torch.logspace(-8, -2, dim)
    eigen_scaling = _random_symmetric_with_spectrum(eigenvalues)
    w_wq_delta = torch.randn(8, dim, dtype=torch.float32, device=device)

    A, B = eora_compute_lora(
        w_wq_delta=w_wq_delta,
        name="test",
        eigen_scaling_diag_matrix=eigen_scaling,
        rank=rank,
        dtype=torch.float32,
        device=device,
    )

    assert A.shape == (rank, dim)
    assert B.shape == (8, rank)
    assert torch.isfinite(A).all()
    assert torch.isfinite(B).all()
    assert torch.isfinite(B @ A).all()


def test_eora_compute_lora_handles_leading_zero_columns():
    """A rank-deficient covariance must not crash the SVD on aarch64.

    ``eigh`` returns ascending eigenvalues, so a covariance with fewer usable
    modes than dimensions leaves all-zero columns at the front of the SVD
    input. PyTorch links NVPL LAPACK on aarch64 (GB10), and its float32
    ``sgesdd`` aborts on that layout with ``SLASCL parameter number 4`` and a
    SIGBUS/heap-corruption crash. Run in a child process so the native abort is
    reported as a failed exit status instead of taking pytest down.
    """

    script = """
import torch

from gptqmodel.eora.eora import eora_compute_lora

dim = 64
eigenvalues = torch.zeros(dim, dtype=torch.float64)
eigenvalues[-9:] = torch.linspace(0.1, 1.0, 9)
torch.manual_seed(0)
w_wq_delta = torch.randn(64, dim, dtype=torch.float32)

A, B = eora_compute_lora(
    w_wq_delta=w_wq_delta,
    name="leading-zero-columns",
    eigen_scaling_diag_matrix=torch.diag(eigenvalues),
    rank=4,
    dtype=torch.float32,
    device=torch.device("cpu"),
)
assert A.shape == (4, dim), A.shape
assert B.shape == (64, 4), B.shape
assert torch.isfinite(A).all()
assert torch.isfinite(B).all()
"""
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root), *filter(None, env.get("PYTHONPATH", "").split(os.pathsep))]
    )
    result = subprocess.run(
        [sys.executable, "-P", "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )

    assert result.returncode == 0, (
        f"EoRA SVD child exited {result.returncode}\n"
        f"stdout:\n{result.stdout[-2000:]}\n"
        f"stderr:\n{result.stderr[-2000:]}"
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
def test_eora_compute_lora_runs_on_mps_and_matches_cpu():
    """MPS has no float64: the eigensolve must not cast the covariance to float64 on MPS."""

    torch.manual_seed(0)
    dim, rows, rank = 32, 16, 4
    x = torch.randn(128, dim, dtype=torch.float32)
    covariance = x.T @ x / x.shape[0]
    w_wq_delta = torch.randn(rows, dim, dtype=torch.float32) * 1e-2

    cpu_A, cpu_B = eora_compute_lora(
        w_wq_delta=w_wq_delta.clone(),
        name="test",
        eigen_scaling_diag_matrix=covariance.clone(),
        rank=rank,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    mps = torch.device("mps")
    mps_A, mps_B = eora_compute_lora(
        w_wq_delta=w_wq_delta.to(mps),
        name="test",
        eigen_scaling_diag_matrix=covariance.to(mps),
        rank=rank,
        dtype=torch.float32,
        device=mps,
    )

    assert mps_A.device.type == "mps"
    assert mps_B.device.type == "mps"
    torch.testing.assert_close((mps_B @ mps_A).cpu(), cpu_B @ cpu_A, rtol=1e-3, atol=1e-5)
