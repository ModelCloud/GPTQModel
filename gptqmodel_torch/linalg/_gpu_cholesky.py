# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA/HIP Cholesky factorization for real inputs."""

from __future__ import annotations

import math

import torch

from ._gpu_bridge import load_kernel, supported_device


def _supported(matrix: torch.Tensor, *, upper: bool, check_errors: bool) -> bool:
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
    if n <= 32:
        # Ada's checked FP32 path reads status before returning.
        if check_errors and matrix.dtype == torch.float32 and not torch.version.hip and n > 22:
            return False
        return matrix.ndim == 2 or 0 < math.prod(matrix.shape[:-2]) <= 128
    if n <= 64:
        batch = math.prod(matrix.shape[:-2])
        if not 1 <= batch <= 128:
            return False
        if matrix.dtype == torch.float64:
            return torch.version.hip is not None or n <= 44
        if torch.version.hip:
            return n <= 40 or (n <= 48 and batch >= 64)
        return n <= 48 and batch >= 3
    if matrix.ndim != 2 or matrix.dtype != torch.float64:
        return False
    if torch.version.hip:
        if 288 <= n <= 1024:
            return n % 32 == 0
        return n % 64 == 0 and 1024 < n <= (1088 if upper else 1536)
    return (192 <= n <= 512 and n % 32 == 0) or (576 <= n <= 2048 and n % 64 == 0)


def cholesky_ex_supported(
    matrix: torch.Tensor, *, upper: bool = False, check_errors: bool = False
) -> bool:
    """Check the operand envelope for :func:`cholesky_ex`."""

    return _supported(matrix, upper=upper, check_errors=check_errors)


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

    return _supported(matrix, upper=upper, check_errors=True)


def _unchecked_cholesky(matrix: torch.Tensor, *, upper: bool = False) -> torch.Tensor:
    factor, info = load_kernel("cholesky").factor(matrix, upper)
    torch._linalg_check_errors(info, "linalg.cholesky", is_matrix=matrix.ndim == 2)
    return factor


def cholesky(matrix: torch.Tensor, *, upper: bool = False) -> torch.Tensor:
    """Return the triangular Cholesky factor and check positive definiteness."""

    if not cholesky_supported(matrix, upper=upper):
        raise ValueError("unsupported input for CUDA/HIP cholesky")
    return _unchecked_cholesky(matrix, upper=upper)
