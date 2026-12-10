# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA CUDA backend for NF28 (lossless fp32) and NF57 (lossless fp64).

This module is a thin CUDA-specific facade over :mod:`gptqmodel_nfx.device`,
which owns the shared ``NfxDeviceLinear`` wrapper.  It adds the decode entry
points and an optional decode-to-dense + cuBLAS path for large batches, and it
fails clearly on a ROCm build instead of silently running the HIP kernels.
"""

from __future__ import annotations

import torch

from . import _ext
from .device import NfxDeviceLinear


def is_cuda() -> bool:
    """Whether this build runs the NVIDIA CUDA kernels (not ROCm)."""

    return torch.cuda.is_available() and torch.version.hip is None


def available() -> bool:
    """Whether the CUDA NFX kernels can be built and loaded on this host."""

    return is_cuda() and _ext.available()


def _require_cuda() -> None:
    if torch.version.hip is not None:
        raise RuntimeError(
            "gptqmodel_nfx.cuda is the NVIDIA CUDA backend, but this build is "
            "ROCm/HIP; use gptqmodel_nfx.hip instead"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("gptqmodel_nfx.cuda requires a visible CUDA device")


def _module():
    _require_cuda()
    return _ext.load()


def decode_fp32(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    n: int,
    k: int,
    *,
    threads: int = 256,
) -> torch.Tensor:
    """Decode an NF28 matrix to its exact ``float32`` values on the device."""

    return _module().decode28(packed, escapes, exp_base, n, k, threads)


def decode_bits(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    n: int,
    k: int,
    *,
    threads: int = 256,
) -> torch.Tensor:
    """Decode an NF57 matrix to its exact 64-bit patterns (``int64``)."""

    return _module().decode57_bits(packed, escapes, exp_base, n, k, threads)


class NfxCudaLinear(NfxDeviceLinear):
    """NF28/NF57 linear layer on an NVIDIA GPU.

    ``fast=True`` decodes the weight to a dense tensor and runs cuBLAS when the
    batch is at least ``fast_min_rows`` rows; otherwise it uses the fused tiled
    GEMV.  The dense copy is per-call and never cached.
    """

    load_kernel = staticmethod(_module)


__all__ = [
    "NfxCudaLinear",
    "available",
    "decode_bits",
    "decode_fp32",
    "is_cuda",
]
