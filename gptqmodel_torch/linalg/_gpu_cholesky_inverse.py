# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cholesky inverse for dense, unbatched CUDA and HIP factors."""

from __future__ import annotations

import torch

from ._gpu_bridge import load_kernel, supported_device


def _matrix_storage(tensor: torch.Tensor) -> bool:
    return (
        type(tensor) is torch.Tensor
        and tensor.layout == torch.strided
        and (tensor.is_contiguous() or tensor.stride() == (1, tensor.size(0)))
        and not tensor.is_neg()
        and not (torch.is_grad_enabled() and tensor.requires_grad)
    )


def cholesky_inverse_supported(
    factor: torch.Tensor, *, upper: bool = False, out: torch.Tensor | None = None,
) -> bool:
    """Return whether the validated GPU kernel can consume this factor."""
    if factor.ndim != 2 or factor.dtype not in (torch.float32, torch.float64):
        return False
    size = factor.shape[0]
    if size <= 64:
        if torch.version.hip is None:
            measured_size = 1 <= size <= (63 if factor.dtype == torch.float32 else 64)
        else:
            measured_size = size >= (47 if factor.dtype == torch.float32 else 17)
    elif factor.dtype == torch.float32:
        measured_size = (128 <= size <= 1536 and size % 16 == 0) or (256 <= size <= 8192 and size % 32 == 0)
    else:
        measured_size = size <= 2048 or (size <= 4096 and size % 64 == 0)
    return (
        measured_size
        and factor.shape[0] == factor.shape[1]
        and _matrix_storage(factor)
        and supported_device(factor, kernel="cholesky_inverse")
        and (
            out is None or (
                out.shape == factor.shape and out.dtype == factor.dtype and out.device == factor.device
                and _matrix_storage(out)
                and (not out.is_inference() or torch.is_inference_mode_enabled())
                and (out is factor or not torch._C._overlaps(out, factor))
            )
        )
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
    result, info = load_kernel("cholesky_inverse", factor.device).cholesky_inverse(factor, upper, out)
    if out is not None:
        # Direct native writes bypass Torch's in-place version tracking.
        torch.autograd.graph.increment_version(out)
    pivot = int(info.item())
    if pivot:
        raise torch.linalg.LinAlgError(
            f"cholesky_inverse: The diagonal element {pivot} is zero, the inversion could not be "
            "completed because the input matrix is singular."
        )
    return result if out is None else out
