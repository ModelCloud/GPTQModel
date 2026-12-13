# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CUDA/HIP symmetric eigendecomposition for small matrices and batches."""

from __future__ import annotations

import torch

from ._gpu_bridge import load_kernel, supported_device


def _max_rows(dtype: torch.dtype, batch: int) -> int:
    if torch.version.hip:
        if dtype == torch.float64:
            return 48
        return 44 if batch >= 8 else 36
    if dtype == torch.float64:
        return 24 if batch >= 32 else 22
    return 6


def eigh_supported(matrix: torch.Tensor, *, UPLO: str = "L") -> bool:
    """Whether the validated forward-only kernel can handle the matrix."""
    if not (
        UPLO in ("L", "U")
        and supported_device(matrix)
        and matrix.layout == torch.strided
        and not matrix.is_neg()
        and matrix.dtype in (torch.float32, torch.float64)
        and matrix.ndim in (2, 3)
        and torch.autograd.forward_ad._current_level < 0
        and (not torch.is_grad_enabled() or not matrix.requires_grad)
    ):
        return False
    rows = matrix.size(-1)
    batch = matrix.size(0) if matrix.ndim == 3 else 1
    return (
        matrix.size(-2) == rows
        and 1 <= rows <= _max_rows(matrix.dtype, batch)
        and 1 <= batch <= 64
        and (torch.version.hip is None or rows > 1 or batch == 1)
    )


def eigh(matrix: torch.Tensor, *, UPLO: str = "L") -> torch.return_types.linalg_eigh:
    """Return ascending eigenvalues and the corresponding eigenvector columns."""
    if not eigh_supported(matrix, UPLO=UPLO):
        raise ValueError("native eigh requires an eligible square CUDA or ROCm matrix and UPLO L or U")
    return _unchecked_eigh(matrix, UPLO=UPLO)


def _unchecked_eigh(matrix: torch.Tensor, *, UPLO: str = "L") -> torch.return_types.linalg_eigh:
    values, vectors, status = load_kernel("eigh").eigh(matrix, UPLO == "L")
    # Torch eigh synchronizes for solver status. Let torch handle non-finite
    # input or any failure to converge within the bounded Jacobi iteration.
    if (status if status.numel() == 1 else status.any()).item():
        return torch.linalg.eigh(matrix, UPLO=UPLO)
    return torch.return_types.linalg_eigh((values, vectors))
