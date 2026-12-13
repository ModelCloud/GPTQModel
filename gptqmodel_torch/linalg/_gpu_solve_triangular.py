# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Custom CUDA/HIP FP64 triangular systems for CPTC YAQA block feedback."""

from __future__ import annotations

import torch

from ._gpu_bridge import load_kernel, supported_device


def solve_triangular_supported(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    upper: bool = False,
    unitriangular: bool = False,
    left: bool = True,
) -> bool:
    """Whether the measured CUDA/HIP batch and layouts cover these operands."""
    if not left or not supported_device(A) or type(B) is not torch.Tensor:
        return False
    if A.layout != torch.strided or B.layout != torch.strided:
        return False
    if A.dtype != torch.float64 or B.dtype != A.dtype or B.device != A.device:
        return False
    if (torch.is_grad_enabled() and (A.requires_grad or B.requires_grad)) or A.is_neg() or B.is_neg():
        return False
    if A.ndim != 3 or B.ndim != 3:
        return False
    batch, rows, width = B.shape
    return (
        rows in (8, 16)
        and A.shape == (batch, rows, rows)
        and 512 <= width <= 4096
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
    """Solve the batched triangular system without materializing either view."""
    if not solve_triangular_supported(A, B, upper=upper, unitriangular=unitriangular, left=left):
        raise ValueError("operands are outside the CUDA/HIP triangular solve envelope")
    return load_kernel("solve_triangular").solve_triangular(A, B, upper, unitriangular)
