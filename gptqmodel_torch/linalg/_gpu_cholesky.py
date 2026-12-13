# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA/HIP Cholesky factorization for real inputs."""

from __future__ import annotations

import math

import torch

from ._gpu_bridge import load_kernel, supported_device


def _supported(matrix: torch.Tensor, *, check_errors: bool) -> bool:
    """Check whether the native kernel accepts the input without compiling it."""

    if not isinstance(matrix, torch.Tensor) or not supported_device(matrix):
        return False
    if matrix.layout != torch.strided or matrix.dtype not in (torch.float32, torch.float64) or matrix.ndim < 2:
        return False
    if matrix.is_neg() or (matrix.requires_grad and torch.is_grad_enabled()):
        return False
    n = matrix.shape[-1]
    if n == 0 or matrix.shape[-2] != n:
        return False
    if not (matrix.is_contiguous() or (matrix.ndim == 2 and matrix.stride() == (1, n))):
        return False
    # A single block handles small independent factorizations. The GPU
    # speed crossover depends on dtype and whether Torch checks status.
    if torch.version.hip:
        small_limit = 32
    elif matrix.dtype == torch.float32:
        small_limit = 16 if check_errors else 24
    else:
        small_limit = 32
    if n <= small_limit:
        return matrix.ndim == 2 or 0 < math.prod(matrix.shape[:-2]) <= 128
    # The blocked algorithm beats the native solver only for the measured
    # FP64 Hessian orders. Larger FP32 matrices use Torch's solver.
    if matrix.ndim != 2 or matrix.dtype != torch.float64:
        return False
    if torch.version.hip:
        return n in (384, 512, 768, 1024)
    return 256 <= n <= 2048 and n % 128 == 0


def cholesky_ex_supported(
    matrix: torch.Tensor, *, upper: bool = False, check_errors: bool = False
) -> bool:
    """Check the operand envelope for :func:`cholesky_ex`."""

    return _supported(matrix, check_errors=check_errors)


def _unchecked_cholesky_ex(
    matrix: torch.Tensor, *, upper: bool = False, check_errors: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    factor, info = load_kernel("cholesky").factor(matrix, upper)
    if check_errors:
        torch._linalg_check_errors(info, "linalg.cholesky_ex", is_matrix=matrix.ndim == 2)
    return torch.return_types.linalg_cholesky_ex((factor, info))


def cholesky_ex(
    matrix: torch.Tensor, *, upper: bool = False, check_errors: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the factor and a device-local int32 first failing pivot."""

    if not cholesky_ex_supported(matrix, upper=upper, check_errors=check_errors):
        raise ValueError("unsupported input for CUDA/HIP cholesky_ex")
    return _unchecked_cholesky_ex(matrix, upper=upper, check_errors=check_errors)


def cholesky_supported(matrix: torch.Tensor, *, upper: bool = False) -> bool:
    """Check the operand envelope for the checked Cholesky factorization."""

    return _supported(matrix, check_errors=True)


def _unchecked_cholesky(matrix: torch.Tensor, *, upper: bool = False) -> torch.Tensor:
    factor, info = load_kernel("cholesky").factor(matrix, upper)
    torch._linalg_check_errors(info, "linalg.cholesky", is_matrix=matrix.ndim == 2)
    return factor


def cholesky(matrix: torch.Tensor, *, upper: bool = False) -> torch.Tensor:
    """Return the triangular Cholesky factor and check positive definiteness."""

    if not cholesky_supported(matrix, upper=upper):
        raise ValueError("unsupported input for CUDA/HIP cholesky")
    return _unchecked_cholesky(matrix, upper=upper)
