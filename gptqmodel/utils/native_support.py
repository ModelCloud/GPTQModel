# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared native-extension support checks for FITQ and CPTC."""

from __future__ import annotations

import torch

from ..models._const import DEVICE, normalize_device
from .arch import cuda_capability, rocm_arch


_RDNA4 = ("gfx1200", "gfx1201")


def native_supported(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    family = normalize_device(device)
    if family == DEVICE.ROCM:
        return rocm_arch(device) in _RDNA4
    if family == DEVICE.CUDA:
        capability = cuda_capability(device)
        return capability is not None and capability >= (8, 0)
    return False


def host_supported() -> bool:
    return any(native_supported(torch.device("cuda", index)) for index in range(torch.cuda.device_count()))
