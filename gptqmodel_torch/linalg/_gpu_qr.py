# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native CUDA/HIP Householder QR."""

from __future__ import annotations

import torch

from ._gpu_bridge import _device_target, load_kernel, supported_device


def _blocked_supported(matrix: torch.Tensor) -> bool:
    if matrix.ndim != 2 or matrix.dtype != torch.float64:
        return False
    rows, columns = matrix.shape
    if rows != columns or rows < 160:
        return False
    if torch.version.hip is None:
        return rows <= 2048 and rows % 32 == 0
    return (rows <= 512 and rows % 32 == 0) or (rows <= 2560 and rows % 64 == 0)


def qr_supported(
    matrix: torch.Tensor, mode: str = "reduced", *, out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Whether the measured CUDA/HIP envelope includes this QR factorization."""
    if not (
        out is None
        and mode in ("reduced", "complete")
        and matrix.ndim >= 2
        and matrix.shape[-2] > 0
        and matrix.shape[-1] > 0
        and matrix.dtype in (torch.float32, torch.float64)
        and matrix.is_contiguous()
        and not matrix.is_neg()
        and (not torch.is_grad_enabled() or not matrix.requires_grad)
        and torch.autograd.forward_ad._current_level < 0
        and supported_device(matrix, kernel="qr")
    ):
        return False
    rows, columns = matrix.shape[-2:]
    batch = matrix.numel() // (rows * columns)
    if rows < columns:
        return 2 <= rows <= 64 and 32 <= columns <= 128 and 8 <= batch <= 32
    if mode == "complete":
        return columns < rows and 8 <= rows <= 128 and columns <= 64 and 8 <= batch <= 32
    if rows <= 64:
        return 0 < batch <= 32
    if rows == columns and rows <= 128:
        if _device_target(matrix.device) == "sm_120" and batch == 1:
            return rows <= 96 or (rows == 128 and matrix.dtype == torch.float64)
        return 0 < batch <= 32
    if 0 < batch <= 32 and rows <= 256 and columns < rows:
        if torch.version.hip is not None:
            return columns <= 96 and (rows <= 128 or columns <= 64 or batch >= 2)
        if matrix.dtype == torch.float64:
            return columns <= 96 and (rows <= 128 or batch >= 2)
        return ((rows <= 128 and columns <= 96 and batch >= 2)
                or (columns <= 64 and batch >= 4))
    if 256 < rows <= 512 and columns <= 64 and 0 < batch <= 32:
        if torch.version.hip is not None:
            return columns <= 32 or batch >= 2
        if matrix.dtype == torch.float64:
            return columns <= 16 or (batch >= 2 and columns <= 40) or batch >= 3
        return columns <= 8 or (batch >= 3 and columns <= 48) or batch >= 8
    return (rows == columns == 256 and batch == 8) or _blocked_supported(matrix)


def _unchecked_qr(
    matrix: torch.Tensor, mode: str = "reduced", *, out: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    extension = load_kernel("qr", matrix.device)
    if _blocked_supported(matrix):
        factors = extension.qr_blocked(matrix)
    else:
        factors = extension.qr(matrix, mode == "complete")
    return torch.return_types.linalg_qr(factors)


def qr(matrix: torch.Tensor, *, mode: str = "reduced") -> tuple[torch.Tensor, torch.Tensor]:
    """Return the QR factors of ``matrix`` on CUDA or ROCm."""
    if not qr_supported(matrix, mode=mode):
        raise ValueError("Native QR requires a supported contiguous FP32 or FP64 matrix in reduced or complete mode")
    return _unchecked_qr(matrix, mode=mode)
