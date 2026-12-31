# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA runtime for Tetra (arXiv:2609.35465) checkpoints.

The fused kernel decodes each packed 48-bit word and consumes the activation
rotation inside the same launch, so the rotated activation is never written to
global memory as a separate tensor.  The checkpoint buffer set is identical to
``TetraLinear``; either kernel can read the same file.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.tetra_cuda_kernel import driver, tetra_cuda_forward, tetra_cuda_supported
from ...utils.backend import BACKEND
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from .tetra_torch import TetraLinear


class TetraCudaLinear(TetraLinear):
    """Tetra linear layer with a fused rotation + decode + GEMM CUDA kernel."""

    # Explicit-only: the portable kernel keeps AUTO order until the fused
    # kernel has a measured model-level decode win.  A positive rank would
    # silently replace ``TetraLinear`` for every CUDA load.
    # Any width is divisible by 1; the inherited `validate` bounds the odd
    # rotation factor (see TetraLinear).
    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.TETRA_CUDA,),
        methods=(METHOD.TETRA,),
        formats={FORMAT.TETRA: 0},
        bits=(2,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CUDA,),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "tetra_cuda"

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        """Validate the CUDA and accelerator prerequisites once per process."""

        if driver is None:
            return False, ImportError("Tetra CUDA requires CUDA Python bindings and NVRTC.")
        if not torch.cuda.is_available() or torch.version.hip is not None:
            return False, RuntimeError("Tetra CUDA requires an NVIDIA GPU.")
        return True, None

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("backend", BACKEND.TETRA_CUDA)
        super().__init__(*args, **kwargs)

    def clear_weight_cache(self) -> None:
        """No decoded-weight cache is retained; the kernel decodes on the fly."""

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input_width(x)
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)

        # Keep unsupported widths and noncanonical checkpoint views on Torch.
        if (not tetra_cuda_supported(self.in_features) or not x.is_cuda or torch.version.hip is not None
                or driver is None or (x.dtype == torch.bfloat16 and torch.cuda.get_device_capability(x.device)[0] < 8)):
            return super().forward(x)
        for name in ("codes", "row_scales", "gain_centroids", "tail", "rotation_signs", "rotation_small", "bias"):
            tensor = getattr(self, name, None)
            if tensor is None:
                continue
            dtype = torch.uint8 if name == "codes" else torch.float32
            if tensor.device != x.device or tensor.dtype != dtype or (name != "bias" and not tensor.is_contiguous()):
                return super().forward(x)

        # Hand the activation view to the kernel unchanged so it can consume
        # contiguous, row-strided and non-viewable row layouts without a full
        # contiguous staging copy.
        with torch.cuda.device(x.device):
            out = tetra_cuda_forward(
                x,
                self.codes,
                self.row_scales,
                self.gain_centroids,
                getattr(self, "tail", None),
                self.rotation_signs,
                self.rotation_small,
                getattr(self, "bias", None),
                self.out_features,
            )
        out = out.reshape(*x.shape[:-1], self.out_features)
        return finish_adapter(x, out, self.adapter)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={getattr(self, 'bias', None) is not None}, nblocks={self.nblocks}, "
            f"tail={self.tail_len}, backend=tetra_cuda"
        )
