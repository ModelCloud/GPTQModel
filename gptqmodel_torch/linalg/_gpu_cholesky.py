# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA/HIP Cholesky factorization for real inputs."""

from __future__ import annotations

import math

import torch

from ._gpu_bridge import _device_target, load_kernel, supported_device


#: Measured unbatched order bands where the native factor beats Torch on the
#: RTX 4090 (``sm_89``), RTX 5090 (``sm_120``) and Radeon AI PRO R9700
#: (``gfx1201``). Each entry maps a target and dtype to ``(lower, upper)``
#: band tuples. Outside them the 48- and 64-row diagonal tiles and the 64-row
#: panel tile leave ragged tails that Torch handles faster.
_CHOLESKY_BANDS = {
    ("sm_89", torch.float64): (((33, 2048),), ((33, 55), (65, 2048))),
    ("sm_89", torch.float32): ((), ((33, 47), (65, 79), (544, 2048))),
    ("sm_120", torch.float64): (((33, 48), (65, 2048)), ((33, 48), (65, 127), (160, 512), (544, 2048))),
    ("sm_120", torch.float32): ((), ((65, 2048),)),
    ("gfx1201", torch.float64): (((33, 64), (136, 2048)), ((33, 64), (136, 2048))),
    ("gfx1201", torch.float32): ((), ((33, 48), (544, 2048))),
}

#: Ada's checked FP32 path adds a host status read, so the 48-row tile only
#: stays ahead of Torch below order 44.
_ADA_CHECKED_FP32 = ((33, 43), (65, 79), (544, 2048))


def _in_bands(bands: tuple[tuple[int, int], ...], n: int) -> bool:
    return any(low <= n <= high for low, high in bands)


def _bands_for(target: str, dtype: torch.dtype, upper: bool, check_errors: bool = False):
    spec = _CHOLESKY_BANDS.get((target, dtype))
    if spec is None:
        return ()
    if check_errors and target == "sm_89" and dtype is torch.float32 and upper:
        return _ADA_CHECKED_FP32
    return spec[1 if upper else 0]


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
        if (
            blackwell
            and check_errors
            and upper
            and matrix.dtype == torch.float64
            and n >= 17
            and matrix.numel() == n * n
        ):
            return False
        return matrix.ndim == 2 or 0 < math.prod(matrix.shape[:-2]) <= 128
    if matrix.ndim == 2:
        # The checked Blackwell upper FP64 path reads a host status whose cost
        # is not recovered below order 512.
        if blackwell and upper and check_errors and matrix.dtype == torch.float64 and n <= 512:
            return False
        return _in_bands(_bands_for(target, matrix.dtype, upper, check_errors), n)
    if n > 64:
        return False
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


def cholesky_ex_supported(
    matrix: torch.Tensor,
    *,
    upper: bool = False,
    check_errors: bool = False,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Check the operand envelope for :func:`cholesky_ex`."""

    return out is None and _supported(matrix, upper=upper, check_errors=check_errors)


def _unchecked_cholesky_ex(
    matrix: torch.Tensor,
    *,
    upper: bool = False,
    check_errors: bool = False,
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
