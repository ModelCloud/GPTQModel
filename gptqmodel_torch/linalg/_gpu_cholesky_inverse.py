# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cholesky inverse for dense CUDA and HIP factors."""

from __future__ import annotations

import torch

from ._gpu_bridge import _device_target, _supported_target, load_kernel


_NO_FAILURE = 0x7F7F7F7F

#: Measured batched order and batch envelopes for each target and dtype.
#: Each band is ``(order_low, order_high, batch_low, batch_high)`` inclusive.
_BATCHED_BANDS = {
    ("sm_89", torch.float32): (
        (1, 3, 1, 32768),
        (4, 5, 1, 16384),
        (6, 8, 1, 8192),
        (9, 47, 1, 32768),
        (48, 64, 2, 32768),
    ),
    ("sm_89", torch.float64): (
        (1, 1, 1, 8192),
        (2, 5, 1, 4096),
        (6, 7, 1, 2048),
        (8, 64, 1, 32768),
    ),
    ("sm_120", torch.float32): (
        (1, 2, 1, 32768),
        (3, 5, 1, 16384),
        (6, 7, 1, 8192),
        (8, 8, 1, 4096),
        (9, 64, 1, 32768),
    ),
    ("sm_120", torch.float64): (
        (1, 1, 1, 16384),
        (2, 39, 1, 32768),
        (40, 63, 1, 1),
        (40, 63, 4, 32768),
        (64, 64, 1, 32768),
    ),
    ("gfx1201", torch.float32): ((25, 64, 2, 16384),),
    ("gfx1201", torch.float64): ((17, 17, 1, 256), (18, 64, 1, 16384)),
}


def _batched_supported(target: str | None, dtype: torch.dtype, size: int, batch: int) -> bool:
    bands = _BATCHED_BANDS.get((target, dtype))
    if bands is None:
        return False
    return any(
        order_low <= size <= order_high and batch_low <= batch <= batch_high
        for order_low, order_high, batch_low, batch_high in bands
    )


def _matrix_storage(tensor: torch.Tensor) -> bool:
    if type(tensor) is not torch.Tensor or tensor.layout != torch.strided or tensor.ndim < 2:
        return False
    if tensor.is_neg() or (torch.is_grad_enabled() and tensor.requires_grad):
        return False
    if tensor.is_contiguous() or tensor.transpose(-1, -2).is_contiguous():
        return True
    if tensor.ndim == 3:
        size = tensor.size(-1)
        batch_stride, row_stride, col_stride = tensor.stride()
        dense = (col_stride == 1 and row_stride == size) or (col_stride == size and row_stride == 1)
        return dense and batch_stride >= size * size
    return False


def cholesky_inverse_supported(
    factor: torch.Tensor, *, upper: bool = False, out: torch.Tensor | None = None,
) -> bool:
    """Return whether the validated GPU kernel can consume this factor."""
    if type(factor) is not torch.Tensor or factor.device.type != "cuda" or factor.ndim < 2:
        return False
    dtype = factor.dtype
    if dtype is not torch.float32 and dtype is not torch.float64:
        return False
    size = factor.size(-1)
    if size == 0 or factor.size(-2) != size:
        return False
    target = _device_target(factor.device)
    if not _supported_target(target, "cholesky_inverse"):
        return False
    if factor.ndim > 2:
        batch = factor.numel() // (size * size)
        measured_size = _batched_supported(target, dtype, size, batch)
    elif size <= 64:
        if torch.version.hip is None:
            measured_size = size <= (63 if dtype is torch.float32 else 64)
        else:
            measured_size = size >= (47 if dtype is torch.float32 else 17)
    elif dtype is torch.float32:
        measured_size = (128 <= size <= 1536 and size % 16 == 0) or (256 <= size <= 8192 and size % 32 == 0)
    else:
        measured_size = size <= 2048 or (size <= 4096 and size % 64 == 0)
    if not measured_size or not _matrix_storage(factor):
        return False
    if out is None:
        return True
    return (
        out.shape == factor.shape and out.dtype == dtype and out.device == factor.device
        and _matrix_storage(out)
        and (not out.is_inference() or torch.is_inference_mode_enabled())
        and (out is factor or not torch._C._overlaps(out, factor))
    )


def cholesky_inverse(
    factor: torch.Tensor, *, upper: bool = False, out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the inverse of the matrix represented by a Cholesky factor."""
    if not cholesky_inverse_supported(factor, upper=upper, out=out):
        raise ValueError("unsupported factor or output for CUDA/HIP cholesky_inverse")
    return _unchecked_cholesky_inverse(factor, upper=upper, out=out)


def _unchecked_cholesky_inverse(
    factor: torch.Tensor, *, upper: bool = False, out: torch.Tensor | None = None,
) -> torch.Tensor:
    result, pivot = load_kernel("cholesky_inverse", factor.device).cholesky_inverse(factor, upper, out)
    if out is not None:
        # Direct native writes bypass Torch's in-place version tracking.
        torch.autograd.graph.increment_version(out)
    if factor.ndim > 2:
        if pivot != _NO_FAILURE:
            size = factor.shape[-1]
            batch = pivot // (size + 1) - 1
            pivot %= size + 1
            raise torch.linalg.LinAlgError(
                f"cholesky_inverse: (Batch element {batch}): The diagonal element {pivot} is zero, "
                "the inversion could not be completed because the input matrix is singular."
            )
        return result if out is None else out
    if pivot:
        raise torch.linalg.LinAlgError(
            f"cholesky_inverse: The diagonal element {pivot} is zero, the inversion could not be "
            "completed because the input matrix is singular."
        )
    return result if out is None else out
