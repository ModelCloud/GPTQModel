# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Batched one-sided Jacobi SVD for small CUDA/HIP matrices."""

from __future__ import annotations

import torch

from ._gpu_bridge import load_kernel, supported_device


def svd_supported(matrix: torch.Tensor, *, full_matrices: bool = True) -> bool:
    """Whether the native solver covers this shape, dtype and device."""
    if not (
        matrix.ndim >= 2
        and matrix.dtype == torch.float32
        and matrix.is_contiguous()
        and not matrix.is_neg()
        and not (torch.is_grad_enabled() and matrix.requires_grad)
        and supported_device(matrix)
    ):
        return False
    m, n = matrix.shape[-2:]
    cols, rows = sorted((m, n))
    if cols == 0 or rows > 128 or (full_matrices and m != n):
        return False
    count = matrix.numel() // (m * n)
    if count > 2**31 - 1:
        return False
    if cols <= 8 and rows <= 16:
        return True
    # Torch's batched small-matrix path ends at 32 rows/columns. For
    # larger matrices, one independent CTA per matrix covers head batches.
    if rows <= 32:
        return False
    if cols <= 64:
        return count >= 8
    return count >= (16 if cols <= 96 else 32)


def svd(matrix: torch.Tensor, *, full_matrices: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the orthogonal factors and descending singular values."""
    if not svd_supported(matrix, full_matrices=full_matrices):
        raise ValueError("Unsupported CUDA/HIP SVD matrix or options")
    return torch.return_types.linalg_svd(load_kernel("svd").svd(matrix))
