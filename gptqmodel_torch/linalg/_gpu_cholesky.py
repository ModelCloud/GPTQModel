# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA/HIP Cholesky factorization for real inputs."""

from __future__ import annotations

import math

import torch

from ._gpu_bridge import _device_target, load_kernel, supported_device


def _supported(matrix: torch.Tensor, *, upper: bool, check_errors: bool) -> bool:
    """Check whether the native kernel accepts the input without compiling it."""

    if not supported_device(matrix, kernel="cholesky"):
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
    target = _device_target(matrix.device)
    blackwell = target == "sm_120"
    if n <= 32:
        # Ada's checked FP32 path reads status before returning.
        if check_errors and matrix.dtype == torch.float32 and n > 22 and target == "sm_89":
            return False
        if blackwell and check_errors and upper and matrix.dtype == torch.float64 and n >= 17 and matrix.numel() == n * n:
            return False
        return matrix.ndim == 2 or 0 < math.prod(matrix.shape[:-2]) <= 128
    if n <= 64:
        batch = math.prod(matrix.shape[:-2])
        if not 1 <= batch <= 128:
            return False
        if blackwell and check_errors and n > 38:
            return False
        if matrix.dtype == torch.float64:
            return torch.version.hip is not None or n <= 44
        if torch.version.hip:
            return n <= 40 or (n <= 48 and batch >= 64)
        if blackwell:
            return n <= 40 and batch >= 64
        return n <= 48 and batch >= 3
    if matrix.ndim != 2:
        return False
    if matrix.dtype == torch.float32:
        if not upper or torch.version.hip:
            return False
        if 576 <= n <= 1024 and n % 64 == 0:
            return True
        return blackwell and n % 32 == 0 and (96 <= n <= 256 or 352 <= n <= 512)
    if torch.version.hip:
        return (160 <= n <= 1024 and n % 32 == 0) or (1088 <= n <= 2048 and n % 64 == 0)
    if blackwell and upper and check_errors and n <= 512:
        return False
    return (96 <= n <= 512 and n % 32 == 0) or (576 <= n <= 2048 and n % 64 == 0)


def cholesky_ex_supported(
    matrix: torch.Tensor, *, upper: bool = False, check_errors: bool = False,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Check the operand envelope for :func:`cholesky_ex`."""

    return out is None and _supported(matrix, upper=upper, check_errors=check_errors)


def _unchecked_cholesky_ex(
    matrix: torch.Tensor, *, upper: bool = False, check_errors: bool = False,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    factor, info = load_kernel("cholesky", matrix.device).factor(matrix, upper)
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


def cholesky_supported(matrix: torch.Tensor, *, upper: bool = False, out: torch.Tensor | None = None) -> bool:
    """Check the operand envelope for the checked Cholesky factorization."""

    return out is None and _supported(matrix, upper=upper, check_errors=True)


def _unchecked_cholesky(matrix: torch.Tensor, *, upper: bool = False, out: torch.Tensor | None = None) -> torch.Tensor:
    factor, info = load_kernel("cholesky", matrix.device).factor(matrix, upper)
    torch._linalg_check_errors(info, "linalg.cholesky", is_matrix=matrix.ndim == 2)
    return factor


def cholesky(matrix: torch.Tensor, *, upper: bool = False) -> torch.Tensor:
    """Return the triangular Cholesky factor and check positive definiteness."""

    if not cholesky_supported(matrix, upper=upper):
        raise ValueError("unsupported input for CUDA/HIP cholesky")
    return _unchecked_cholesky(matrix, upper=upper)
