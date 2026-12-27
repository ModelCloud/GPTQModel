# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Batched one-sided Jacobi SVD for small CUDA/HIP matrices."""

from __future__ import annotations

import sys

import torch

from ._gpu_bridge import _device_target, load_kernel, supported_device


_RECTANGULAR_ROWS = (48, 49, 56, 64, 72, 80, 96, 112, 128)
_CUDA_RECTANGULAR_BATCH_FLOORS = {24: 2, 32: 4}


def svd_supported(
    matrix: torch.Tensor, full_matrices: bool = True, *, driver: str | None = None,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Whether the native solver covers this shape, dtype and device."""
    if not (
        driver is None
        and out is None
        and matrix.ndim >= 2
        and matrix.dtype in (torch.float32, torch.float64)
        and matrix.is_contiguous()
        and not matrix.is_neg()
        and not (torch.is_grad_enabled() and matrix.requires_grad)
        and supported_device(matrix, kernel="svd")
    ):
        return False
    m, n = matrix.shape[-2:]
    cols, rows = sorted((m, n))
    if cols == 0 or rows > 256 or (full_matrices and m != n):
        return False
    count = matrix.numel() // (m * n)
    if count > 2**31 - 1:
        return False
    if rows > 128:
        if torch.version.hip:
            return cols <= 32 and count >= 1
        blackwell = _device_target(matrix.device) == "sm_120"
        if cols <= 16:
            single_matrix_limit = 176 if blackwell else 224
            return count >= (1 if rows <= single_matrix_limit else 2)
        if cols <= 24:
            return count >= (4 if blackwell and rows > 192 else 3)
        if cols <= 32:
            return count >= (8 if blackwell and rows > 224 else 4)
        return False
    if cols <= 8 and rows <= 16:
        return True
    # The small-matrix Torch path is competitive on CUDA. The ROCm path
    # benefits from the native solver through order 32 at these batch sizes.
    if rows <= 32:
        return torch.version.hip is not None and 1 <= count <= 128
    if cols <= (32 if torch.version.hip else 16):
        return count >= 1
    if rows in _RECTANGULAR_ROWS and cols in _CUDA_RECTANGULAR_BATCH_FLOORS:
        return count >= _CUDA_RECTANGULAR_BATCH_FLOORS[cols]
    if cols <= 64:
        if torch.version.hip is None and 49 <= cols == rows:
            # Square CUDA inputs with a wide singular spectrum need a larger
            # batch to amortize the Jacobi work through order 64.
            return count >= 12
        return count >= 8
    return count >= (16 if cols <= 96 else 32)


def svd(matrix: torch.Tensor, *, full_matrices: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the orthogonal factors and descending singular values."""
    if not svd_supported(matrix, full_matrices=full_matrices):
        raise ValueError("Unsupported CUDA/HIP SVD matrix or options")
    return _unchecked_svd(matrix, full_matrices=full_matrices)


def _unchecked_svd(
    matrix: torch.Tensor, full_matrices: bool = True, *, driver: str | None = None,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
):
    return torch.return_types.linalg_svd(load_kernel("svd", matrix.device).svd(matrix))


def pinv_supported(
    matrix: torch.Tensor, *legacy_args, rtol: float | None = None, atol: float | None = None,
    hermitian: bool = False, out: torch.Tensor | None = None, **options,
) -> bool:
    """Whether the native solver covers this matrix and scalar tolerances."""
    return (
        not legacy_args
        and not options
        and out is None
        and not hermitian
        and all(
            tolerance is None or (type(tolerance) in (int, float) and 0 <= tolerance <= sys.float_info.max)
            for tolerance in (atol, rtol)
        )
        and svd_supported(matrix, full_matrices=False)
    )


def pinv(
    matrix: torch.Tensor, *, rtol: float | None = None, atol: float | None = None, hermitian: bool = False,
) -> torch.Tensor:
    """Return the pseudoinverse using a fused Jacobi decomposition and product."""
    if not pinv_supported(matrix, rtol=rtol, atol=atol, hermitian=hermitian):
        raise ValueError("Unsupported CUDA/HIP pseudoinverse matrix or options")
    return _unchecked_pinv(matrix, rtol=rtol, atol=atol, hermitian=hermitian)


def _unchecked_pinv(
    matrix: torch.Tensor, *, rtol: float | None = None, atol: float | None = None, hermitian: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    absolute = 0.0 if atol is None else float(atol)
    if rtol is None:
        relative = 0.0 if absolute > 0 else max(matrix.shape[-2:]) * torch.finfo(matrix.dtype).eps
    else:
        relative = float(rtol)
    return load_kernel("svd", matrix.device).pinv(matrix, absolute, relative)
