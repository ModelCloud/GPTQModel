# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native CUDA/HIP MDBF v1 inference (docs/mdbf-native-kernel.md)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ...models._const import DEVICE, PLATFORM, normalize_device
from ...quantization.config import FORMAT, METHOD
from ...utils import mdbf_native
from ...utils.backend import BACKEND
from . import empty_linear_output
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context
from .mdbf import MDBFLinear


class MDBFNativeLinear(MDBFLinear):
    """MDBF projection with architecture-specific native decode and GEMM."""

    SUPPORTS_BACKENDS = [BACKEND.MDBF_NATIVE]
    SUPPORTS_METHODS = [METHOD.MDBF]
    SUPPORTS_FORMATS = {FORMAT.MDBF: 120}
    SUPPORTS_BITS = [1]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_COMPILE_EAGER_REASON = "MDBF native factor decode is launched eagerly."
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_DEVICES = [DEVICE.CUDA, DEVICE.ROCM]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

    QUANT_TYPE = "mdbf_native"

    @classmethod
    def _validation_targets(cls, device) -> tuple[torch.device, ...]:
        if not torch.cuda.is_available():
            return ()
        if isinstance(device, torch.device):
            if device.index is not None:
                return (device,)
            targets = tuple(torch.device("cuda", index) for index in range(torch.cuda.device_count()))
        elif isinstance(device, int):
            targets = (torch.device("cuda", device),)
        elif isinstance(device, str) and ":" in device:
            targets = (torch.device(device),)
        else:
            family = normalize_device(device)
            if family == DEVICE.CUDA and torch.version.hip is not None:
                raise NotImplementedError(
                    "MDBF native CUDA kernels require an NVIDIA CUDA runtime; use the ROCm native target on AMD GPUs."
                )
            if family == DEVICE.ROCM and torch.version.hip is None:
                raise NotImplementedError("MDBF native HIP kernels require a ROCm runtime.")
            if family not in (DEVICE.CUDA, DEVICE.ROCM):
                raise NotImplementedError(f"MDBF native kernels do not support device family `{family}`.")
            targets = tuple(torch.device("cuda", index) for index in range(torch.cuda.device_count()))
        return targets

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        if not torch.cuda.is_available():
            return False, RuntimeError("MDBF native inference requires a CUDA or ROCm GPU.")
        if not mdbf_native.any_available():
            return False, RuntimeError(
                "MDBF native inference requires an RTX 4090 (SM89), RTX 5090 (SM120), "
                "or Radeon AI PRO R9700 (gfx1201) with a buildable CUDA/HIP toolchain."
            )
        return True, None

    @classmethod
    def validate_device(cls, device) -> None:
        super().validate_device(device)
        targets = cls._validation_targets(device)
        if not targets:
            raise NotImplementedError("MDBF native inference requires a visible GPU.")
        for target in targets:
            if not mdbf_native.supported(target):
                raise NotImplementedError(
                    "MDBF native kernels cover SM89, SM120, and gfx1201; "
                    f"device {target} is not in that architecture set."
                )

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("backend", BACKEND.MDBF_NATIVE)
        super().__init__(*args, **kwargs)
        self._fp16_factor_safety = None

    def clear_weight_cache(self) -> None:
        """Drop the scalar range verdict when checkpoint buffers are replaced."""

        self._fp16_factor_safety = None

    def pack_original(self, linear, *args, **kwargs):
        result = super().pack_original(linear, *args, **kwargs)
        self.clear_weight_cache()
        return result

    def _fp16_factors_safe(self) -> bool:
        if self._fp16_factor_safety is not None:
            return self._fp16_factor_safety
        self._fp16_factor_safety = mdbf_native.fp16_factors_safe(
            self.mdbf_u_row,
            self.mdbf_u_rank,
            self.mdbf_v_row,
            self.mdbf_v_rank,
        )
        return self._fp16_factor_safety

    def forward(self, x):
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(f"MDBF expected an input with {self.in_features} features.")
        if x.numel() == 0:
            return empty_linear_output(x, self.out_features)

        differentiable_bias = self.bias is not None and self.bias.requires_grad
        if torch.is_grad_enabled() and (x.requires_grad or differentiable_bias):
            return super().forward(x)

        with torch.cuda.device(x.device), fp32_epilogue_context(x.device.type):
            rows = x.reshape(-1, self.in_features)
            fp16_fast = x.dtype == torch.float16 and self._fp16_factors_safe()
            output = mdbf_native.linear(
                rows,
                self.mdbf_u_signs,
                self.mdbf_u_row,
                self.mdbf_u_rank,
                self.mdbf_v_signs,
                self.mdbf_v_row,
                self.mdbf_v_rank,
                self.bias,
                fp16_fast=fp16_fast,
            )

        return output.reshape(*x.shape[:-1], self.out_features)


__all__ = ["MDBFNativeLinear"]
