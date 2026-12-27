# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Custom CUDA/HIP triangular solves and CPTC YAQA block feedback."""

from __future__ import annotations

import torch

from ._gpu_bridge import KernelBuildError, _device_target, load_kernel, supported_device


def solve_triangular_supported(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    upper: bool = False,
    unitriangular: bool = False,
    left: bool = True,
) -> bool:
    """Whether the measured CUDA/HIP batch and layouts cover these operands."""
    if not left or type(A) is not torch.Tensor or type(B) is not torch.Tensor:
        return False
    matrix = A.ndim == B.ndim == 2
    if not supported_device(A, kernel="solve_triangular"):
        return False
    if A.layout != torch.strided or B.layout != torch.strided:
        return False
    if A.dtype not in (torch.float32, torch.float64) or B.dtype != A.dtype or B.device != A.device:
        return False
    if (
        (torch.is_grad_enabled() and (A.requires_grad or B.requires_grad))
        or A.is_neg()
        or B.is_neg()
        or torch.autograd.forward_ad._current_level >= 0
    ):
        return False
    if matrix:
        rows, width = B.shape
        if A.shape != (rows, rows) or not (2 <= rows <= 32 and 1 <= width <= 16384):
            return False
        row_major = B.stride(1) == 1 or B.is_contiguous()
        if not row_major and B.stride(0) != 1:
            return False
        if A.dtype == torch.float64 and torch.version.hip is None:
            if rows > 24 and width > 256 and _device_target(A.device) == "sm_120":
                return False
            if rows > 28 and not row_major:
                return width <= 128
        return True
    if A.ndim != 3 or B.ndim != 3 or A.dtype != torch.float64:
        return False
    batch, rows, width = B.shape
    return (
        rows in (8, 16)
        and A.shape == (batch, rows, rows)
        and 256 <= width <= 12288
        and batch * rows == width
        and (B.is_contiguous() or B.stride() == (rows, 1, width))
    )


def solve_triangular(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    upper: bool = False,
    unitriangular: bool = False,
    left: bool = True,
) -> torch.Tensor:
    """Solve the triangular system directly from its operand views."""
    if not solve_triangular_supported(A, B, upper=upper, unitriangular=unitriangular, left=left):
        raise ValueError("operands are outside the CUDA/HIP triangular solve envelope")
    return _unchecked_solve_triangular(A, B, upper=upper, unitriangular=unitriangular)


def _unchecked_solve_triangular(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    upper: bool = False,
    unitriangular: bool = False,
    left: bool = True,
) -> torch.Tensor:
    extension = load_kernel("solve_triangular", A.device)
    solve = extension.solve_matrix if A.ndim == 2 else extension.solve_triangular
    return solve(A, B, upper, unitriangular)


def try_cptc_feedback(factor: torch.Tensor, rows: int) -> torch.Tensor | None:
    """Return packed FP32 feedback for a lower Cholesky factor on the measured GPUs."""
    if (
        torch.compiler.is_compiling()
        or not supported_device(factor, kernel="solve_triangular")
        or factor.layout != torch.strided
        or factor.dtype != torch.float64
        or factor.ndim != 2
        or factor.is_neg()
        or factor.requires_grad
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return None
    width = factor.shape[0]
    if (
        rows not in (8, 16)
        or not 256 <= width <= 12288
        or width % rows
        or factor.shape[1] != width
        or not (factor.is_contiguous() or factor.stride() == (1, width))
    ):
        return None
    try:
        return load_kernel("solve_triangular", factor.device).cptc_feedback(factor, rows)
    except KernelBuildError:
        return None
