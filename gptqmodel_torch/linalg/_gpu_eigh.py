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

#: Unbatched FP64 orders. Without a batch the 48-row template also beats
#: Torch through order 44 on Ada (order 31 stays on Torch) and order 45 on
#: Blackwell.
_FP64_UNBATCHED_BANDS = {
    "sm_89": ((1, 30), (32, 44)),
    "sm_120": ((1, 45),),
    "gfx1201": ((1, 48),),
}

#: Measured rank-four ``(order_low, order_high, batch_low, batch_high)`` bands.
#: Every band was qualified through public dispatch against Torch and an FP64
#: reconstruction oracle; batch sizes where Torch's batched solver overtakes
#: the native kernel stay on Torch. Only FP32 is eligible; Blackwell clears
#: the dispatch overhead only at order 2.
_RANK_FOUR_BANDS = {
    "sm_89": (
        (2, 2, 1, 32768),
        (3, 3, 1, 1024),
        (4, 4, 1, 1280),
        (5, 6, 1, 512),
    ),
    "sm_120": (
        (2, 2, 1, 896),
        (2, 2, 1408, 32768),
    ),
    "gfx1201": (
        (2, 2, 1, 32768),
        (3, 3, 1, 3072),
        (4, 4, 1, 16384),
        (5, 5, 1, 2048),
        (6, 6, 1, 4096),
        (7, 7, 1, 2048),
        (8, 8, 1, 32768),
        (9, 12, 1, 512),
        (13, 13, 1, 128),
        (14, 14, 1, 256),
        (15, 15, 1, 128),
        (16, 16, 1, 256),
        (17, 17, 1, 2048),
        (17, 17, 16384, 32768),
        (18, 18, 1, 32768),
        (19, 19, 1, 2048),
        (19, 19, 16384, 32768),
        (20, 20, 1, 32768),
        (21, 21, 1, 2048),
        (21, 21, 16384, 32768),
        (22, 22, 1, 32768),
        (23, 23, 1, 2048),
        (23, 23, 24576, 32768),
        (24, 24, 1, 32768),
        (25, 25, 1, 2048),
        (25, 25, 24576, 32768),
        (26, 26, 1, 2048),
        (26, 26, 8192, 32768),
        (27, 27, 1, 2048),
        (27, 27, 16384, 32768),
        (28, 28, 1, 2048),
        (28, 28, 16384, 32768),
        (29, 29, 1, 512),
        (29, 29, 24576, 32768),
        (30, 30, 1, 2048),
        (30, 30, 16384, 32768),
        (31, 31, 1, 512),
        (31, 31, 16384, 32768),
        (32, 32, 1, 32768),
    ),
}

#: Measured wide-batch ``(order_low, order_high, batch_low, batch_high)``
#: bands for batches above 64. Every band was qualified through public
#: dispatch against Torch and an FP64 reconstruction oracle.
_WIDE_BATCH_BANDS = {
    ("sm_89", torch.float32): (
        (1, 1, 65, 256),
        (2, 2, 65, 32768),
        (3, 4, 65, 1024),
        (6, 6, 65, 512),
    ),
    ("sm_89", torch.float64): (
        (1, 1, 65, 256),
        (2, 48, 65, 32768),
    ),
    ("sm_120", torch.float32): (
        (1, 1, 65, 32768),
        (2, 2, 65, 768),
        (2, 2, 1536, 8192),
    ),
    ("sm_120", torch.float64): (
        (1, 46, 65, 32768),
        (47, 48, 128, 32768),
    ),
    ("gfx1201", torch.float32): (
        (2, 2, 65, 16384),
        (3, 3, 65, 512),
        (4, 4, 65, 16384),
        (5, 5, 65, 512),
        (6, 6, 65, 4096),
        (7, 7, 65, 512),
        (8, 8, 65, 16384),
        (9, 12, 65, 256),
        (13, 16, 65, 128),
        (17, 22, 65, 32768),
        (23, 32, 65, 512),
        (23, 32, 16384, 32768),
        (33, 44, 65, 16384),
        (45, 46, 65, 512),
        (45, 46, 16384, 32768),
        (47, 48, 65, 128),
    ),
    ("gfx1201", torch.float64): (
        (2, 48, 65, 32768),
    ),
}

_MAX_BATCH = 32768


def _max_rows(dtype: torch.dtype, batch: int, target: str | None) -> int:
    if target == "gfx1201":
        return 48
    if target == "sm_120":
        return 6 if batch == 1 else 2
    return 6


def _rows_supported(rows: int, dtype: torch.dtype, batch: int, target: str | None) -> bool:
    if dtype == torch.float64:
        bands = _FP64_UNBATCHED_BANDS if batch == 1 else _FP64_ROW_BANDS
        return any(low <= rows <= high for low, high in bands.get(target, ()))
    return 1 <= rows <= _max_rows(dtype, batch, target)


def _wide_batch_supported(target: str | None, dtype: torch.dtype, rows: int, batch: int) -> bool:
    return any(
        low <= rows <= high and batch_low <= batch <= batch_high
        for low, high, batch_low, batch_high in _WIDE_BATCH_BANDS.get((target, dtype), ())
    )


def _rank_four_supported(target: str | None, rows: int, batch: int) -> bool:
    return any(
        low <= rows <= high and batch_low <= batch <= batch_high
        for low, high, batch_low, batch_high in _RANK_FOUR_BANDS.get(target, ())
    )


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
        return matrix.dtype == torch.float32 and _rank_four_supported(
            target, rows, matrix.size(0) * matrix.size(1)
        )

    batch = matrix.size(0) if matrix.ndim == 3 else 1
    if matrix.ndim == 3 and batch > 64:
        return _wide_batch_supported(target, matrix.dtype, rows, batch)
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
