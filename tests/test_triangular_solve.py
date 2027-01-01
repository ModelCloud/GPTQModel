# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compiled FP32/FP64 triangular solve used by the quantization pipeline."""

import functools

import pytest
import torch

from gptqmodel.utils.triangular import solve_triangular


ACCELERATOR = torch.cuda.is_available()
needs_accelerator = pytest.mark.skipif(not ACCELERATOR, reason="needs a CUDA or ROCm device")

TOLERANCE = {torch.float32: 1e-6, torch.float64: 1e-14}


@functools.cache
def _native():
    """Return the compiled module, or None when it cannot be built here."""

    if not ACCELERATOR:
        return None
    from gptqmodel_torch import unit_lower_solve_cuda

    return unit_lower_solve_cuda if unit_lower_solve_cuda.unit_lower_solve_available() else None


def _require_native():
    module = _native()
    if module is None:
        pytest.skip("compiled triangular solve extension unavailable")
    return module


def _system(n, batch, dtype, upper, unit, device="cuda", scale=0.05, seed=0):
    """A triangular system with junk in the unused triangle and, for unit
    solves, junk on the diagonal. Both must be ignored."""

    torch.manual_seed(seed)
    eye = torch.eye(n, device=device, dtype=dtype)
    values = torch.randn(*batch, n, n, device=device, dtype=dtype) * scale
    triangle = (torch.triu(values, 1) if upper else torch.tril(values, -1)) + eye * (1.0 if unit else 2.0)
    junk = torch.randn(*batch, n, n, device=device, dtype=dtype) * 7.0
    unused = eye.bool().triu(1) if not upper else eye.bool().tril(-1)
    system = torch.where(unused, junk, triangle)
    if unit:
        system = torch.where(eye.bool(), torch.full_like(system, 9.0), system)
    return system


@needs_accelerator
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("unit", [False, True])
@pytest.mark.parametrize("n", [1, 7, 16, 17, 24, 32])
def test_triangular_solve_matches_float64_oracle(dtype, upper, unit, n):
    _require_native()
    from gptqmodel_torch.unit_lower_solve_cuda import triangular_solve

    for batch, columns in (((), 1), ((2, 3), 128), ((2,), 200)):
        system = _system(n, batch, dtype, upper, unit)
        rhs = torch.randn(*batch, n, columns, device="cuda", dtype=dtype)
        expected = torch.linalg.solve_triangular(system.double(), rhs.double(), upper=upper, unitriangular=unit)
        actual = triangular_solve(system, rhs, upper=upper, unit_diagonal=unit)

        assert actual.dtype == dtype and actual.shape == expected.shape
        relative = ((actual.double() - expected).norm() / expected.norm()).item()
        assert relative < TOLERANCE[dtype], (n, upper, unit, batch, columns, relative)


@needs_accelerator
def test_triangular_solve_accepts_non_contiguous_operands():
    _require_native()
    from gptqmodel_torch.unit_lower_solve_cuda import triangular_solve

    system = _system(16, (2,), torch.float32, upper=False, unit=False)
    wide = torch.randn(2, 16, 128, device="cuda")
    rhs = wide[..., :64]
    assert not rhs.is_contiguous()

    expected = torch.linalg.solve_triangular(system.double(), rhs.double(), upper=False)
    actual = triangular_solve(system, rhs)
    assert ((actual.double() - expected).norm() / expected.norm()).item() < 1e-6


@needs_accelerator
def test_triangular_solve_rejects_unsupported_operands():
    module = _require_native()
    supported = module.triangular_solve_supported

    assert not supported(torch.randn(16, 16), torch.randn(16, 4))  # CPU
    half = torch.randn(2, 16, 16, device="cuda", dtype=torch.float16)
    assert not supported(half, torch.randn(2, 16, 4, device="cuda", dtype=torch.float16))
    big = torch.randn(2, 33, 33, device="cuda")
    assert not supported(big, torch.randn(2, 33, 4, device="cuda"))
    system = _system(16, (1, 4), torch.float32, False, False)
    assert not supported(system, torch.randn(2, 4, 16, 8, device="cuda"))  # broadcast batch

    with pytest.raises(ValueError, match="triangular_solve needs"):
        module.triangular_solve(torch.randn(16, 16), torch.randn(16, 4))


@needs_accelerator
def test_triangular_solve_rejects_gradient_operands():
    _require_native()
    from gptqmodel_torch.unit_lower_solve_cuda import triangular_solve

    system = _system(16, (), torch.float32, upper=False, unit=False)
    rhs = torch.randn(16, 8, device="cuda", requires_grad=True)
    with pytest.raises(ValueError, match="forward only"):
        triangular_solve(system, rhs)


@needs_accelerator
def test_quantization_helper_uses_the_kernel_and_falls_back():
    _require_native()
    system = _system(16, (3,), torch.float32, upper=False, unit=False)
    rhs = torch.randn(3, 16, 64, device="cuda")
    expected = torch.linalg.solve_triangular(system, rhs, upper=False)
    actual = solve_triangular(system, rhs)
    assert ((actual - expected).norm() / expected.norm()).item() < 1e-6

    # Systems above the kernel's 32-row limit keep the library solve, bit-exactly.
    wide_system = _system(33, (), torch.float32, upper=False, unit=False)
    wide_rhs = torch.randn(33, 8, device="cuda")
    reference = torch.linalg.solve_triangular(wide_system, wide_rhs, upper=False)
    torch.testing.assert_close(solve_triangular(wide_system, wide_rhs), reference, rtol=0, atol=0)

    # FP64 stays FP64 on both paths.
    fp64_system = _system(16, (2,), torch.float64, upper=True, unit=False)
    fp64_rhs = torch.randn(2, 16, 32, device="cuda", dtype=torch.float64)
    fp64_expected = torch.linalg.solve_triangular(fp64_system, fp64_rhs, upper=True)
    fp64_actual = solve_triangular(fp64_system, fp64_rhs, upper=True)
    assert fp64_actual.dtype == torch.float64
    assert ((fp64_actual - fp64_expected).norm() / fp64_expected.norm()).item() < 1e-14


def test_quantization_helper_falls_back_on_cpu():
    torch.manual_seed(3)
    system = _system(16, (2,), torch.float32, upper=False, unit=False, device="cpu")
    rhs = torch.randn(2, 16, 64)
    reference = torch.linalg.solve_triangular(system, rhs, upper=False)
    torch.testing.assert_close(solve_triangular(system, rhs), reference, rtol=0, atol=0)


@needs_accelerator
def test_right_solve_pattern_used_by_fitq_and_tetra():
    """``solve(factor.t(), error.t()).t()`` must match the library solve."""

    _require_native()
    for n, rows in ((16, 4096), (24, 2048)):
        torch.manual_seed(4)
        factor = (torch.randn(n, n, device="cuda").tril(-1) * 0.05 + torch.eye(n, device="cuda")).t().contiguous()
        error = torch.randn(rows, n, device="cuda")
        expected = torch.linalg.solve_triangular(factor.t(), error.t(), upper=False).t()
        actual = solve_triangular(factor.t(), error.t(), upper=False).t()
        assert ((actual - expected).norm() / expected.norm()).item() < 1e-6


def test_quantization_helper_tolerates_an_older_extension(monkeypatch):
    """A gptqmodel-torch older than this package has no general op; fall back."""

    import gptqmodel.utils.triangular as module

    class _OlderExtension:
        pass

    monkeypatch.setattr(module, "_native", _OlderExtension())
    torch.manual_seed(7)
    system = _system(16, (2,), torch.float32, upper=False, unit=False, device="cpu")
    rhs = torch.randn(2, 16, 8)
    reference = torch.linalg.solve_triangular(system, rhs, upper=False)
    torch.testing.assert_close(module.solve_triangular(system, rhs), reference, rtol=0, atol=0)


@needs_accelerator
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("negative_system", [False, True])
def test_triangular_solve_lazy_negative(dtype, negative_system):
    native = _require_native()
    system = torch.eye(16, device="cuda", dtype=dtype)
    rhs = torch.ones(16, 2, device="cuda", dtype=dtype)
    if negative_system:
        actual = native.triangular_solve(system._neg_view(), rhs)
    else:
        actual = native.triangular_solve(system, rhs._neg_view())
    torch.testing.assert_close(actual, -rhs)


@needs_accelerator
def test_unit_lower_lazy_negative_forward_backward():
    native = _require_native()
    system = torch.eye(16, device="cuda")
    system[1, 0] = 0.5
    rhs = torch.ones(16, 2, device="cuda", requires_grad=True)
    actual = native.unit_lower_solve(system._neg_view(), rhs._neg_view())
    expected = torch.linalg.solve_triangular(-system, -rhs, upper=False, unitriangular=True)
    torch.testing.assert_close(actual, expected)
    grad = torch.ones_like(actual)
    actual_grad, = torch.autograd.grad(actual, rhs, grad._neg_view())
    expected_grad, = torch.autograd.grad(expected, rhs, -grad)
    torch.testing.assert_close(actual_grad, expected_grad)
