# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA/HIP Cholesky factorization for real inputs."""

from __future__ import annotations

import math

import torch

from ._gpu_bridge import _device_target, _supported_target, load_kernel


#: Measured unbatched order bands where the native factor beats Torch on the
#: RTX 4090 (``sm_89``), RTX 5090 (``sm_120``) and Radeon AI PRO R9700
#: (``gfx1201``). Each entry maps a target and dtype to ``(lower, upper)``
#: band tuples. The compact triangular tile update lets the native kernel win
#: across almost every order above the 32-row register/tile threshold.
_CHOLESKY_BANDS = {
    ("sm_89", torch.float64): (((33, 2048),), ((33, 2048),)),
    ("sm_89", torch.float32): (((33, 55),), ((33, 2048),)),
    ("sm_120", torch.float64): (((33, 2048),), ((33, 2048),)),
    ("sm_120", torch.float32): (((33, 43), (65, 87)), ((33, 2048),)),
    ("gfx1201", torch.float64): (((33, 2048),), ((33, 2048),)),
    ("gfx1201", torch.float32): (((33, 64), (257, 2048)), ((33, 64), (257, 2048))),
}

#: Torch takes an aligned fast path on multiples of eight for these orders.
_CHOLESKY_SKIPS = {
    ("sm_89", torch.float32, True): ((72, 512, 8),),
}

#: Measured batched ``(order_low, order_high, batch_low, batch_high)`` bands.
#: R9700 and NVIDIA FP64 win across every batched order through 64; Ada and
#: Blackwell FP32 drop the smallest batches at the upper orders.
_BATCHED_BANDS = {
    ("sm_89", torch.float64): ((1, 64, 1, 65536),),
    ("sm_89", torch.float32): ((1, 55, 1, 65536), (56, 64, 2, 65536)),
    ("sm_120", torch.float64): ((1, 64, 1, 65536),),
    ("sm_120", torch.float32): ((1, 46, 1, 65536), (47, 64, 2, 65536)),
    ("gfx1201", torch.float64): ((1, 64, 1, 65536),),
    ("gfx1201", torch.float32): ((1, 64, 1, 65536),),
}

_MAX_BATCH = 65536


def _in_bands(bands: tuple[tuple[int, int], ...], n: int) -> bool:
    return any(low <= n <= high for low, high in bands)


def _skipped(target: str, dtype: torch.dtype, upper: bool, n: int) -> bool:
    for low, high, step in _CHOLESKY_SKIPS.get((target, dtype, upper), ()):
        if low <= n <= high and n % step == 0:
            return True
    return False


def _bands_for(target: str, dtype: torch.dtype, upper: bool):
    spec = _CHOLESKY_BANDS.get((target, dtype))
    if spec is None:
        return ()
    return spec[1 if upper else 0]


def _batched_supported(target: str, dtype: torch.dtype, n: int, batch: int) -> bool:
    return any(
        order_low <= n <= order_high and batch_low <= batch <= batch_high
        for order_low, order_high, batch_low, batch_high in _BATCHED_BANDS.get((target, dtype), ())
    )


def _supported(matrix: torch.Tensor, *, upper: bool) -> bool:
    """Check whether the native kernel accepts the input without compiling it."""

    if type(matrix) is not torch.Tensor or matrix.device.type != "cuda":
        return False
    target = _device_target(matrix.device)
    if not _supported_target(target, "cholesky"):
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
    if matrix.ndim == 2:
        if n <= 32:
            return True
        return _in_bands(_bands_for(target, matrix.dtype, upper), n) and not _skipped(
            target, matrix.dtype, upper, n
        )
    batch = math.prod(matrix.shape[:-2])
    if n <= 32:
        return 0 < batch <= _MAX_BATCH
    if n > 64:
        return False
    if not 1 <= batch <= _MAX_BATCH:
        return False
    return _batched_supported(target, matrix.dtype, n, batch)


def cholesky_ex_supported(
    matrix: torch.Tensor,
    *,
    upper: bool = False,
    check_errors: bool = False,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Check the operand envelope for :func:`cholesky_ex`."""

    return out is None and _supported(matrix, upper=upper)


def _unchecked_cholesky_ex(
    matrix: torch.Tensor,
    *,
    upper: bool = False,
    check_errors: bool = False,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    kernel = load_kernel("cholesky", matrix.device)
    if check_errors:
        factor, info, failed = kernel.factor_checked(matrix, upper)
        if failed:
            torch._linalg_check_errors(info, "linalg.cholesky_ex", is_matrix=matrix.ndim == 2)
    else:
        factor, info = kernel.factor(matrix, upper)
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

    return out is None and _supported(matrix, upper=upper)


def _unchecked_cholesky(matrix: torch.Tensor, *, upper: bool = False, out: torch.Tensor | None = None) -> torch.Tensor:
    factor, info, failed = load_kernel("cholesky", matrix.device).factor_checked(matrix, upper)
    if failed:
        torch._linalg_check_errors(info, "linalg.cholesky", is_matrix=matrix.ndim == 2)
    return factor


def cholesky(matrix: torch.Tensor, *, upper: bool = False) -> torch.Tensor:
    """Return the triangular Cholesky factor and check positive definiteness."""

    if not cholesky_supported(matrix, upper=upper):
        raise ValueError("unsupported input for CUDA/HIP cholesky")
    return _unchecked_cholesky(matrix, upper=upper)
