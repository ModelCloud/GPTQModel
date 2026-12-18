# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28/NF57 payloads feed the compiled triangular solve bit exactly."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.utils.triangular import solve_triangular, solve_triangular_nfx
from gptqmodel_nfx import nf12, nf28, nf57
from gptqmodel_nfx import triangular_solve as nfx_triangular_solve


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


def _triangular_system(n, dtype, *, upper, unit, seed=0):
    """A well-conditioned triangular system; unit diagonals hold junk."""

    torch.manual_seed(seed)
    noise = torch.randn(n, n, device="cuda", dtype=dtype) * 0.05
    strict = torch.triu(noise, 1) if upper else torch.tril(noise, -1)
    if unit:
        diagonal = 0.25 + torch.rand(n, device="cuda", dtype=dtype)
    else:
        diagonal = torch.full((n,), 2.0, device="cuda", dtype=dtype)
    return strict + torch.diag(diagonal)


@needs_accelerator
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [8, 16, 24, 32])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("unit", [False, True])
@pytest.mark.parametrize("width", [48, 1025])
def test_fused_nfx_solve_matches_decode_then_solve(dtype, n, upper, unit, width):
    """The fused kernel matches the compiled solve and is close to the FP64 oracle."""

    codec = CODECS[dtype]
    system = _triangular_system(n, dtype, upper=upper, unit=unit)
    rhs = _rhs(n, width, dtype)
    packed, escapes, exp_base = codec.encode(system)
    decoded = codec.decode(packed, escapes, exp_base, n=n, k=n)
    assert torch.equal(decoded, system)

    fused = nfx_triangular_solve(
        packed, escapes, exp_base, rhs, upper=upper, unit_diagonal=unit
    )
    compiled = solve_triangular(decoded, rhs, upper=upper, unit_diagonal=unit)
    library = torch.linalg.solve_triangular(
        decoded, rhs, upper=upper, unitriangular=unit
    )
    oracle = torch.linalg.solve_triangular(
        decoded.double(), rhs.double(), upper=upper, unitriangular=unit
    )

    assert fused.dtype == dtype
    assert fused.shape == rhs.shape
    assert torch.equal(fused, compiled), "fused decode+solve changed the arithmetic"
    assert _relative(fused, library) < TOLERANCE[dtype]
    assert _relative(fused, oracle) < TOLERANCE[dtype]


@needs_accelerator
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [24, 32])
def test_fused_nfx_solve_matches_general_native_upper(dtype, n):
    """The fallback compiled upper solve uses the same accumulation order."""

    from gptqmodel_torch import unit_lower_solve_cuda

    if not unit_lower_solve_cuda.unit_lower_solve_available():
        pytest.skip("compiled triangular solve extension unavailable")
    native_solve = unit_lower_solve_cuda.triangular_solve

    codec = CODECS[dtype]
    system = _triangular_system(n, dtype, upper=True, unit=False)
    rhs = _rhs(n, 48, dtype)
    packed, escapes, exp_base = codec.encode(system)
    decoded = codec.decode(packed, escapes, exp_base, n=n, k=n)

    fused = nfx_triangular_solve(packed, escapes, exp_base, rhs, upper=True)
    compiled = native_solve(decoded, rhs, upper=True)

    assert torch.equal(fused, compiled)


@needs_accelerator
@pytest.mark.parametrize("dtype,exponents", [(torch.float32, (-130, 127)), (torch.float64, (-1025, 1023))])
@pytest.mark.parametrize("upper", [False, True])
def test_fused_and_general_solve_preserve_extreme_diagonal_quotients(dtype, exponents, upper):
    from gptqmodel_torch import unit_lower_solve_cuda

    diagonal = torch.tensor([2.0**power for power in exponents] * 12, device="cuda", dtype=dtype)
    system = torch.diag(diagonal)
    rhs = diagonal[:, None].expand(-1, 48).contiguous()
    packed, escapes, exp_base = CODECS[dtype].encode(system)
    expected = torch.ones_like(rhs)

    fused = nfx_triangular_solve(packed, escapes, exp_base, rhs, upper=upper)
    general = unit_lower_solve_cuda.triangular_solve(system, rhs, upper=upper)

    torch.testing.assert_close(fused, expected, rtol=0, atol=0)
    torch.testing.assert_close(general, expected, rtol=0, atol=0)


@needs_accelerator
def test_fused_nfx_solve_validates_operands():
    n = 16
    system = _triangular_system(n, torch.float32, upper=False, unit=False)
    rhs = _rhs(n, 8, torch.float32)
    packed, escapes, exp_base = nf28.encode(system)

    with pytest.raises(RuntimeError, match="expected"):
        nfx_triangular_solve(packed, escapes, exp_base, rhs[:8])
    with pytest.raises(RuntimeError, match="dtype|expected"):
        nfx_triangular_solve(packed, escapes, exp_base, rhs.double())

    big = _triangular_system(40, torch.float32, upper=False, unit=False)
    big_packed, big_escapes, big_base = nf28.encode(big)
    with pytest.raises(RuntimeError, match="1..32"):
        nfx_triangular_solve(big_packed, big_escapes, big_base, _rhs(40, 4, torch.float32))


@needs_accelerator
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("unit", [False, True])
def test_fused_nf12_solve_matches_float64_oracle(upper, unit):
    """NF12 unpacks its tiled BF16 groups, solves in FP32 and rounds once."""

    n = 64  # NF12 requires K % 64 == 0, so this is its smallest square system
    system = _triangular_system(n, torch.bfloat16, upper=upper, unit=unit)
    rhs = _rhs(n, 32, torch.bfloat16)
    packed, escapes, exp_base = nf12.codec.encode(system)
    decoded = nf12.codec.decode(packed, escapes, exp_base, n=n, k=n)
    assert torch.equal(decoded, system)

    fused = nfx_triangular_solve(
        packed, escapes, exp_base, rhs, upper=upper, unit_diagonal=unit
    )
    reference = torch.linalg.solve_triangular(
        decoded.float(), rhs.float(), upper=upper, unitriangular=unit
    ).to(torch.bfloat16)
    oracle = torch.linalg.solve_triangular(
        decoded.double(), rhs.double(), upper=upper, unitriangular=unit
    )

    assert fused.dtype == torch.bfloat16
    assert fused.shape == rhs.shape
    assert _relative(fused, reference) < 1e-2
    assert _relative(fused, oracle) < 1e-2


@needs_accelerator
@pytest.mark.parametrize(
    "dtype,codec,n,tolerance",
    [
        (torch.bfloat16, nf12.codec, 64, 1e-2),
        (torch.float32, nf28, 24, 1e-6),
        (torch.float64, nf57, 24, 1e-14),
    ],
)
def test_fused_nfx_solve_handles_escaped_groups(dtype, codec, n, tolerance):
    """A wide exponent span escapes a group; decode must still be bit exact."""

    system = _triangular_system(n, dtype, upper=False, unit=False)
    system[0, n - 1] = torch.tensor(1e-30, dtype=dtype, device="cuda")
    rhs = _rhs(n, 16, dtype)
    packed, escapes, exp_base = codec.encode(system)
    assert escapes.shape[0] > 0, "fixture did not force an escaped group"
    decoded = codec.decode(packed, escapes, exp_base, n=n, k=n)
    assert torch.equal(decoded, system)

    fused = nfx_triangular_solve(packed, escapes, exp_base, rhs)
    oracle = torch.linalg.solve_triangular(decoded.double(), rhs.double(), upper=False)
    assert _relative(fused, oracle) < tolerance


def test_fused_nfx_helper_falls_back_on_cpu():
    """The helper decodes and solves on CPU instead of failing the build path."""

    n = 16
    torch.manual_seed(0)
    system = torch.tril(torch.randn(n, n) * 0.05, -1) + torch.eye(n) * 2.0
    rhs = torch.randn(n, 8)
    packed, escapes, exp_base = nf28.encode(system)

    actual = solve_triangular_nfx(packed, escapes, exp_base, rhs)
    expected = torch.linalg.solve_triangular(system, rhs, upper=False)
    assert torch.allclose(actual, expected, rtol=0, atol=1e-6)
