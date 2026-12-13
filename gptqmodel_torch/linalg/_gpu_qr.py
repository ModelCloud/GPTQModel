# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native CUDA/HIP Householder QR for small matrices."""

from __future__ import annotations

import torch

from ._gpu_bridge import load_kernel, supported_device


def qr_supported(matrix: torch.Tensor, *, mode: str = "reduced") -> bool:
    """Whether the measured CUDA/HIP envelope includes this QR factorization."""
    if not (
        mode == "reduced"
        and matrix.ndim >= 2
        and 0 < matrix.shape[-1] <= matrix.shape[-2] <= 256
        and matrix.dtype in (torch.float32, torch.float64)
        and matrix.is_contiguous()
        and not matrix.is_neg()
        and (not torch.is_grad_enabled() or not matrix.requires_grad)
        and torch.autograd.forward_ad._current_level < 0
        and supported_device(matrix)
    ):
        return False
    rows, columns = matrix.shape[-2:]
    batch = matrix.numel() // (rows * columns)
    if rows <= 64:
        return 0 < batch <= 32
    if rows == columns == 128:
        return 8 <= batch <= 32 or (torch.version.hip is not None and batch == 1)
    return rows == columns == 256 and batch == 8


def qr(matrix: torch.Tensor, *, mode: str = "reduced") -> tuple[torch.Tensor, torch.Tensor]:
    """Return the reduced QR factors of ``matrix`` on CUDA or ROCm."""
    if not qr_supported(matrix, mode=mode):
        raise ValueError("Native QR requires a supported contiguous FP32 or FP64 matrix in reduced mode")
    return torch.return_types.linalg_qr(load_kernel("qr").qr(matrix))
