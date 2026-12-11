# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28/NF57 payloads feed the compiled triangular solve bit exactly."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.utils.triangular import solve_triangular
from gptqmodel_nfx import nf28, nf57


ACCELERATOR = torch.cuda.is_available()
needs_accelerator = pytest.mark.skipif(not ACCELERATOR, reason="needs a CUDA or ROCm device")

TOLERANCE = {torch.float32: 1e-6, torch.float64: 1e-14}
CODECS = {torch.float32: nf28, torch.float64: nf57}


def _system(n, dtype, seed=0):
    """A well-conditioned lower-triangular system on the accelerator."""

    torch.manual_seed(seed)
    eye = torch.eye(n, device="cuda", dtype=dtype)
    strict = torch.tril(torch.randn(n, n, device="cuda", dtype=dtype) * 0.05, -1)
    return strict + eye * 2.0


def _rhs(n, columns, dtype, seed=1):
    torch.manual_seed(seed)
    return torch.randn(n, columns, device="cuda", dtype=dtype)


def _round_trip(codec, value):
    """Encode/decode ``value`` and assert the documented lossless contract."""

    packed, escapes, exp_base = codec.encode(value)
    decoded = codec.decode(packed, escapes, exp_base, n=value.shape[0], k=value.shape[1])
    assert decoded.dtype == value.dtype
    assert decoded.shape == value.shape
    assert torch.equal(decoded, value), "NFX round trip is not bit exact"
    return decoded


def _relative(actual, expected):
    return ((actual.double() - expected).norm() / expected.norm()).item()


@needs_accelerator
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [16, 24])
def test_nfx_round_trip_composes_with_triangular_solve(dtype, n):
    from gptqmodel_torch import unit_lower_solve_cuda as native

    assert native.unit_lower_solve_available(), "compiled triangular solve extension failed to build"

    system = _system(n, dtype)
    rhs = _rhs(n, 16, dtype)
    decoded_system = _round_trip(CODECS[dtype], system)
    decoded_rhs = _round_trip(CODECS[dtype], rhs)

    assert native.triangular_solve_supported(decoded_system, decoded_rhs)

    actual = solve_triangular(decoded_system, decoded_rhs)
    library = torch.linalg.solve_triangular(decoded_system, decoded_rhs, upper=False)
    oracle = torch.linalg.solve_triangular(decoded_system.double(), decoded_rhs.double(), upper=False)

    assert actual.dtype == dtype
    assert actual.shape == rhs.shape
    assert _relative(actual, library) < TOLERANCE[dtype]
    assert _relative(actual, oracle) < TOLERANCE[dtype]
