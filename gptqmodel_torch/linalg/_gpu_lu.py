# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Pivoted LU for small dense systems on NVIDIA CUDA and AMD ROCm."""

from __future__ import annotations

import math

import torch

from ._gpu_bridge import _device_target, load_kernel, supported_device


#: Orders covered by the wide single-RHS LU path. Each was timed through the
#: public dispatcher; the batch caps below are where it stops beating Torch.
_WIDE_SOLVE_ORDERS = (33, 36, 40, 44, 48, 52, 56, 60, 64)

#: ``(orders, low_batch, high_batch)`` tiers per target and dtype. The R9700
#: loses its wide-order lead once the batch passes 224, except for orders
#: 48-64, which keep winning out to 448 or 512. Order 64 also dips back to
#: parity around batch 200, so its winning range resumes at 256.
_WIDE_SOLVE_TIERS = {
    ("sm_89", torch.float32): (((33, 36, 40, 44, 48, 52, 56, 60, 64), 1, 1024),),
    ("sm_89", torch.float64): (((33, 36, 40, 44, 48, 52, 56, 60, 64), 1, 256),),
    ("sm_120", torch.float32): (((33, 36, 40, 44, 48, 52, 56, 60, 64), 1, 8192),),
    ("sm_120", torch.float64): (((33, 36, 40, 44, 48, 52, 56, 60, 64), 1, 256),),
    ("gfx1201", torch.float32): (
        ((48, 64), 1, 512),
        ((56, 60), 1, 448),
        ((33, 36, 40, 44, 52), 1, 224),
    ),
    ("gfx1201", torch.float64): (
        ((48, 56, 60), 1, 512),
        ((64,), 1, 192),
        ((64,), 256, 512),
        ((33, 36, 40, 44, 52), 1, 96),
    ),
}

#: Largest wide order that still wins with a batch of one.
_WIDE_SOLVE_UNBATCHED = {
    ("sm_89", torch.float32): 56,
    ("sm_89", torch.float64): 36,
    ("sm_120", torch.float32): 64,
    ("sm_120", torch.float64): 44,
    ("gfx1201", torch.float32): 64,
    ("gfx1201", torch.float64): 64,
}

_MAX_BATCH = 32768

#: ``(order_low, order_high, batch_low, batch_high)`` bands for single-RHS
#: systems through order 32. Each edge was timed through the public dispatcher;
#: cells that regress at higher batches fall back to Torch.
_SOLVE_BANDS = {
    ("sm_89", torch.float32): ((1, 32, 1, 32768),),
    ("sm_89", torch.float64): (
        (1, 1, 1, 8192),
        (2, 2, 1, 4096),
        (3, 3, 1, 2048),
        (4, 7, 1, 2048),
        (8, 8, 1, 1024),
        (9, 16, 1, 1024),
        (17, 19, 1, 512),
        (20, 32, 1, 32768),
    ),
    ("sm_120", torch.float32): (
        (1, 8, 1, 32768),
        (9, 9, 1, 16384),
        (10, 10, 1, 16384),
        (11, 16, 1, 32768),
        (17, 19, 1, 1024),
        (20, 20, 1, 1024),
        (21, 22, 1, 2048),
        (23, 23, 1, 4096),
        (24, 27, 1, 1024),
        (28, 32, 1, 32768),
    ),
    ("sm_120", torch.float64): (
        (1, 1, 1, 4096),
        (2, 2, 1, 2048),
        (3, 5, 1, 1024),
        (6, 16, 1, 512),
        (17, 19, 1, 1),
        (17, 19, 32, 512),
        (20, 24, 1, 1),
        (20, 24, 32, 32768),
        (25, 32, 1, 32768),
    ),
    ("gfx1201", torch.float32): (
        (1, 16, 1, 32768),
        (17, 21, 1, 4096),
        (22, 32, 1, 32768),
    ),
    ("gfx1201", torch.float64): (
        (1, 16, 1, 32768),
        (17, 22, 256, 1024),
        (23, 23, 256, 32768),
        (24, 24, 256, 1024),
        (24, 24, 4096, 32768),
        (25, 27, 256, 32768),
        (28, 32, 256, 1024),
        (28, 32, 4096, 32768),
    ),
}

_INV_BANDS = {
    ("sm_89", torch.float32): (
        (1, 2, 1, 32768),
        (3, 5, 1, 16384),
        (6, 8, 1, 8192),
        (9, 32, 1, 32768),
    ),
    ("sm_89", torch.float64): (
        (1, 1, 1, 16384),
        (2, 2, 1, 8192),
        (3, 3, 1, 4096),
        (4, 4, 1, 4096),
        (5, 5, 1, 2048),
        (6, 6, 1, 2048),
        (7, 8, 1, 1024),
        (9, 9, 1, 32768),
        (10, 10, 1, 4096),
        (11, 16, 1, 1024),
        (17, 32, 1, 32768),
    ),
    ("sm_120", torch.float32): (
        (1, 11, 1, 32768),
        (12, 13, 1, 16384),
        (14, 14, 1, 8192),
        (15, 15, 1, 2048),
        (16, 16, 1, 8192),
        (17, 24, 1, 32768),
        (25, 27, 1, 2048),
        (28, 28, 1, 512),
        (29, 29, 1, 1024),
        (30, 31, 1, 1024),
        (32, 32, 1, 1024),
    ),
    ("sm_120", torch.float64): (
        (1, 6, 1, 32768),
        (7, 7, 1, 4096),
        (8, 8, 1, 1024),
        (9, 11, 1, 32768),
        (12, 12, 1, 1024),
        (12, 12, 4096, 16384),
        (13, 15, 1, 32768),
        (16, 16, 1, 512),
        (17, 31, 1, 32768),
        (32, 32, 256, 32768),
    ),
    ("gfx1201", torch.float32): (
        (1, 16, 1, 32768),
        (17, 19, 1, 2048),
        (20, 22, 1, 1024),
        (23, 23, 1, 2048),
        (24, 26, 1, 1024),
        (27, 27, 1, 2048),
        (28, 29, 1, 1024),
        (30, 30, 1, 2048),
        (31, 31, 1, 32768),
        (32, 32, 1, 512),
    ),
    ("gfx1201", torch.float64): (
        (1, 16, 1, 32768),
        (17, 32, 1, 256),
    ),
}


def _in_bands(bands, n: int, batch: int) -> bool:
    return any(low_n <= n <= high_n and low_b <= batch <= high_b for low_n, high_n, low_b, high_b in bands)


def _wide_solve_supported(target: str | None, dtype: torch.dtype, n: int, batch: int) -> bool:
    if n not in _WIDE_SOLVE_ORDERS:
        return False
    if batch == 1:
        return n <= _WIDE_SOLVE_UNBATCHED.get((target, dtype), 0)
    return any(
        n in orders and low <= batch <= high
        for orders, low, high in _WIDE_SOLVE_TIERS.get((target, dtype), ())
    )


def _multi_rhs_supported(target: str | None, dtype: torch.dtype, n: int, batch: int) -> bool:
    """Return whether the dense-RHS envelope covers this order, width and batch.

    The TWLA Cayley transform supplies a square right-hand side, so the width
    tracks the order. Every tier below was timed at widths 8, 16, 32 and 64
    through the public dispatcher.
    """

    if dtype == torch.float64:
        if target == "gfx1201":
            # Orders 17-20 only win with a wide RHS; the narrow widths lose.
            return n <= 16
        return n <= 20 or (n <= 24 and batch >= 2)
    if target == "gfx1201":
        return n <= 16 or batch <= 256
    if target == "sm_120":
        return n <= 24 or (n <= 32 and batch >= 128)
    return True


def _matrix_supported(matrix: torch.Tensor) -> bool:
    return (
        supported_device(matrix, kernel="lu")
        and matrix.layout == torch.strided
        and matrix.dtype in (torch.float32, torch.float64)
        and not matrix.requires_grad
        and not matrix.is_neg()
        and matrix.ndim >= 2
        and matrix.shape[-2] == matrix.shape[-1]
        and 1 <= matrix.shape[-1] <= 64
        and (matrix.ndim <= 3 or matrix.is_contiguous())
    )


def solve_ex_supported(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    *,
    left: bool = True,
    check_errors: bool = False,
    out=None,
) -> bool:
    """Return whether the native solver covers the supplied operands."""

    if not (
        left
        and out is None
        and _matrix_supported(matrix)
        and type(rhs) is torch.Tensor
        and rhs.device == matrix.device
        and rhs.dtype == matrix.dtype
        and rhs.layout == torch.strided
        and not rhs.requires_grad
        and not rhs.is_neg()
        and rhs.is_contiguous()
        and rhs.ndim == matrix.ndim
        and rhs.shape[:-1] == matrix.shape[:-1]
    ):
        return False
    n = matrix.shape[-1]
    batch = math.prod(matrix.shape[:-2])
    if not 1 <= batch <= _MAX_BATCH:
        return False
    target = _device_target(matrix.device)
    if n > 32:
        return rhs.shape[-1] == 1 and _wide_solve_supported(target, matrix.dtype, n, batch)
    if rhs.shape[-1] == 1:
        return _in_bands(_SOLVE_BANDS.get((target, matrix.dtype), ()), n, batch)
    if not 2 <= rhs.shape[-1] <= 64:
        return False
    if batch > 512:
        return False
    return _multi_rhs_supported(target, matrix.dtype, n, batch)


def _unchecked_solve_ex(matrix, rhs, *, left=True, check_errors=False, out=None):
    result, info = load_kernel("lu", matrix.device).solve_ex(matrix, rhs)
    if check_errors:
        torch._linalg_check_errors(info, "torch.linalg.solve_ex", is_matrix=matrix.ndim == 2)
    return torch.return_types.linalg_solve_ex((result, info))


def solve_ex(matrix: torch.Tensor, rhs: torch.Tensor, *, left: bool = True, check_errors: bool = False):
    """Solve matching left-hand matrix systems and return LAPACK pivot status."""

    if not solve_ex_supported(matrix, rhs, left=left):
        raise ValueError("native solve_ex requires supported FP32 or FP64 GPU matrix operands")
    return _unchecked_solve_ex(matrix, rhs, left=left, check_errors=check_errors)


def solve_supported(matrix: torch.Tensor, rhs: torch.Tensor, *, left: bool = True, out=None) -> bool:
    """Return whether the native solver covers the supplied operands."""

    return solve_ex_supported(matrix, rhs, left=left, out=out)


def _unchecked_solve(matrix, rhs, *, left=True, out=None):
    result, info = load_kernel("lu", matrix.device).solve_ex(matrix, rhs)
    torch._linalg_check_errors(info, "torch.linalg.solve", is_matrix=matrix.ndim == 2)
    return result


def solve(matrix: torch.Tensor, rhs: torch.Tensor, *, left: bool = True) -> torch.Tensor:
    """Solve matching left-hand matrix systems, checking for singularity."""

    if not solve_supported(matrix, rhs, left=left):
        raise ValueError("native solve requires supported FP32 or FP64 GPU matrix operands")
    return _unchecked_solve(matrix, rhs, left=left)


def inv_ex_supported(matrix: torch.Tensor, *, check_errors: bool = False, out=None) -> bool:
    """Return whether the native inverse covers the supplied matrix."""

    if out is not None or not _matrix_supported(matrix):
        return False
    n = matrix.shape[-1]
    batch = math.prod(matrix.shape[:-2])
    if not 1 <= batch <= _MAX_BATCH:
        return False
    target = _device_target(matrix.device)
    return _in_bands(_INV_BANDS.get((target, matrix.dtype), ()), n, batch)


def _unchecked_inv_ex(matrix, *, check_errors=False, out=None):
    inverse, info = load_kernel("lu", matrix.device).inv_ex(matrix)
    if check_errors:
        torch._linalg_check_errors(info, "linalg.inv_ex", is_matrix=matrix.ndim == 2)
    return torch.return_types.linalg_inv_ex((inverse, info))


def inv_ex(matrix: torch.Tensor, *, check_errors: bool = False):
    """Invert matrices and return LAPACK pivot status."""

    if not inv_ex_supported(matrix):
        raise ValueError("native inv_ex requires supported FP32 or FP64 GPU matrices")
    return _unchecked_inv_ex(matrix, check_errors=check_errors)


def inv_supported(matrix: torch.Tensor, *, out=None) -> bool:
    """Return whether the native inverse covers the supplied matrix."""

    return inv_ex_supported(matrix, out=out)


def _unchecked_inv(matrix, *, out=None):
    inverse, info = load_kernel("lu", matrix.device).inv_ex(matrix)
    torch._linalg_check_errors(info, "linalg.inv", is_matrix=matrix.ndim == 2)
    return inverse


def inv(matrix: torch.Tensor) -> torch.Tensor:
    """Invert matrices, checking for singularity."""

    if not inv_supported(matrix):
        raise ValueError("native inv requires supported FP32 or FP64 GPU matrices")
    return _unchecked_inv(matrix)
