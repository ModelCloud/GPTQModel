# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CUDA/HIP symmetric eigendecomposition for small, unbatched matrices."""

from __future__ import annotations

import torch

from ._gpu_bridge import load_kernel, supported_device


def _max_rows(dtype: torch.dtype) -> int:
    if torch.version.hip:
        return 32
    return 16 if dtype == torch.float64 else 4


def eigh_supported(matrix: torch.Tensor, *, UPLO: str = "L") -> bool:
    """Whether the validated forward-only kernel can handle the matrix."""
    return (
        UPLO in ("L", "U")
        and supported_device(matrix)
        and matrix.layout == torch.strided
        and not matrix.is_neg()
        and matrix.dtype in (torch.float32, torch.float64)
        and matrix.ndim == 2
        and matrix.size(0) == matrix.size(1)
        and 1 <= matrix.size(0) <= _max_rows(matrix.dtype)
        and (not torch.is_grad_enabled() or not matrix.requires_grad)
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
    if status.item():
        return torch.linalg.eigh(matrix, UPLO=UPLO)
    return torch.return_types.linalg_eigh((values, vectors))
