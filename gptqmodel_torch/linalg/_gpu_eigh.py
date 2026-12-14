# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CUDA/HIP symmetric eigendecomposition for small matrices and batches."""

from __future__ import annotations

import torch

from ._gpu_bridge import _device_target, load_kernel, supported_device


#: FP64 orders where the native Jacobi solver beats Torch. The 32-row kernel
#: template loses at orders 29-32 on Ada and 31-32 on Blackwell, while the
#: 48-row template wins again from order 33. Bands are inclusive.
_FP64_ROW_BANDS = {
    "sm_89": ((1, 28), (33, 36)),
    "sm_120": ((1, 30), (33, 38)),
    "gfx1201": ((1, 48),),
}

#: Largest order admitted for rank-four FP32 batches on each measured target.
#: Blackwell only clears the dispatch overhead at order 2.
_RANK_FOUR_ROWS = {"sm_89": 6, "sm_120": 2, "gfx1201": 32}


def _max_rows(dtype: torch.dtype, batch: int, target: str | None) -> int:
    if target == "gfx1201":
        return 48
    if target == "sm_120":
        return 6 if batch == 1 else 2
    return 6


def _rows_supported(rows: int, dtype: torch.dtype, batch: int, target: str | None) -> bool:
    if dtype == torch.float64:
        return any(low <= rows <= high for low, high in _FP64_ROW_BANDS.get(target, ()))
    return 1 <= rows <= _max_rows(dtype, batch, target)


def eigh_supported(
    matrix: torch.Tensor,
    *,
    UPLO: str = "L",
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Whether the validated forward-only kernel can handle the matrix."""
    if not (
        out is None
        and UPLO in ("L", "U")
        and supported_device(matrix, kernel="eigh")
        and matrix.layout == torch.strided
        and not matrix.is_neg()
        and matrix.dtype in (torch.float32, torch.float64)
        and 2 <= matrix.ndim <= 4
        and torch.autograd.forward_ad._current_level < 0
        and (not torch.is_grad_enabled() or not matrix.requires_grad)
    ):
        return False
    rows = matrix.size(-1)
    if matrix.size(-2) != rows:
        return False
    target = _device_target(matrix.device)
    if matrix.ndim == 4:
        limit = _RANK_FOUR_ROWS.get(target)
        max_batch = 256 if rows <= 12 else 64
        return (
            limit is not None
            and matrix.dtype == torch.float32
            and 2 <= rows <= limit
            and 1 <= matrix.size(0) * matrix.size(1) <= max_batch
        )

    batch = matrix.size(0) if matrix.ndim == 3 else 1
    return (
        _rows_supported(rows, matrix.dtype, batch, target)
        and 1 <= batch <= 64
        and (target != "gfx1201" or rows > 1 or batch == 1)
    )


def eigh(matrix: torch.Tensor, *, UPLO: str = "L") -> torch.return_types.linalg_eigh:
    """Return ascending eigenvalues and the corresponding eigenvector columns."""
    if not eigh_supported(matrix, UPLO=UPLO):
        raise ValueError("native eigh requires an eligible square CUDA or ROCm matrix and UPLO L or U")
    return _unchecked_eigh(matrix, UPLO=UPLO)


def _unchecked_eigh(
    matrix: torch.Tensor,
    *,
    UPLO: str = "L",
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.return_types.linalg_eigh:
    values, vectors, failed = load_kernel("eigh", matrix.device).eigh(matrix, UPLO == "L")
    if failed:
        return torch.linalg.eigh(matrix, UPLO=UPLO)
    return torch.return_types.linalg_eigh((values, vectors))
