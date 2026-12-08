# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Backend-safe upper Cholesky used by the quantizers."""

import subprocess
import sys

import pytest
import torch

from gptqmodel.utils.torch_linalg import (
    MIN_TRANSPOSED_UPPER_DIM,
    cholesky_upper,
    uses_transposed_upper,
)


def _spd(n, *, dtype=torch.float64, seed=0, batch=0):
    generator = torch.Generator().manual_seed(seed)
    shape = (batch, n, n) if batch else (n, n)
    a = torch.randn(*shape, generator=generator, dtype=dtype)
    eye = torch.eye(n, dtype=dtype).expand(*shape)
    if batch:
        return a @ a.transpose(-1, -2) + n * eye
    return a @ a.T + n * eye


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [64, 256])
def test_cholesky_upper_is_bit_identical_to_torch(dtype, n):
    A = _spd(n, dtype=dtype)
    expected = torch.linalg.cholesky(A, upper=True)
    actual = cholesky_upper(A)
    # Accelerate's upper path and ``cholesky(..).mT`` produce the same values
    # (the lower and upper factorizations agree bit-for-bit on this host), so
    # the workaround never trades accuracy for safety.
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cholesky_upper_is_upper_and_reconstructs(dtype):
    n = 128
    A = _spd(n, dtype=dtype)
    U = cholesky_upper(A)
    assert torch.equal(U, torch.triu(U))
    residual = U.T @ U - A
    scale = A.abs().max()
    assert (residual.abs().max() / scale) < (3e-2 if dtype is torch.float32 else 1e-12)


def test_cholesky_upper_batched():
    A = _spd(48, batch=4)
    expected = torch.linalg.cholesky(A, upper=True)
    actual = cholesky_upper(A)
    assert actual.shape == (4, 48, 48)
    assert torch.equal(actual, expected)


def test_cholesky_upper_out_reuses_the_buffer():
    n = 96
    A = _spd(n)
    out = torch.empty_like(torch.linalg.cholesky(A))
    returned = cholesky_upper(A, out=out)
    assert returned is out
    assert torch.equal(out, torch.linalg.cholesky(A, upper=True))


def test_uses_transposed_upper_only_rewrites_macos_float64_cpu():
    fp64 = _spd(MIN_TRANSPOSED_UPPER_DIM)
    fp32 = fp64.to(torch.float32)
    expected = sys.platform == "darwin"
    assert uses_transposed_upper(fp64) is expected
    assert uses_transposed_upper(fp32) is False
    # Below the threshold the raw call is kept verbatim.
    assert uses_transposed_upper(_spd(MIN_TRANSPOSED_UPPER_DIM - 1)) is False
    if torch.backends.mps.is_available():
        # MPS has no float64, so the guard must reject its tensors by device.
        assert uses_transposed_upper(fp32.to("mps")) is False


@pytest.mark.skipif(sys.platform != "darwin", reason="Accelerate is macOS-only")
def test_large_float64_upper_cholesky_does_not_crash():
    """Regression guard for the Accelerate ``uplo='U'`` heap corruption.

    A single float64 call at 2048 rows killed the process ~80% of the time
    before the workaround; the subprocess keeps the test suite alive if the
    platform regresses.
    """

    script = """
import sys
import torch
from gptqmodel.utils.torch_linalg import cholesky_upper

n = 2048
x = torch.randn(n, n, dtype=torch.float64)
A = x @ x.T + n * torch.eye(n, dtype=torch.float64)
U = cholesky_upper(A)
assert torch.equal(U, torch.triu(U))
print("OK", flush=True)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    assert "OK" in completed.stdout
