# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Triton runtime for Tetra (arXiv:2609.35465) checkpoints.

The fused kernel decodes each packed 48-bit word and consumes the activation
rotation inside the same launch, so the rotated activation is never written to
global memory as a separate tensor.  The checkpoint buffer set is identical to
``TetraLinear``; either kernel can read the same file.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ._compile_support import COMPILE_LEVEL
from .tetra_torch import TetraLinear


# Triton is optional.  Without it this class must still import so the backend
# registry (and the generated compile matrix) can describe every shipped
# kernel; ``validate_once`` then reports the missing runtime.
try:
    from ...quantization.tetra_triton_kernel import (
        _kernel_index_tensors,
        tetra_triton_forward,
        tetra_triton_supported,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - exercised without Triton
    if (exc.name or "").partition(".")[0] != "triton":
        raise
    _kernel_index_tensors = None
    tetra_triton_supported = None
    tetra_triton_forward = None


class TetraTritonLinear(TetraLinear):
    """Tetra linear layer with a fused rotation + decode + GEMM Triton kernel."""

    SUPPORTS_BACKENDS = [BACKEND.TETRA_TRITON]
    SUPPORTS_METHODS = [METHOD.TETRA]
    # Explicit-only: the portable kernel keeps AUTO order until the fused
    # kernel has a measured model-level decode win.  A positive rank would
    # silently replace ``TetraLinear`` for every CUDA/ROCm load.
    SUPPORTS_FORMATS = {FORMAT.TETRA: 0}
    SUPPORTS_BITS = [2]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = ""
    SUPPORTS_AUTO_PADDING = True
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_DEVICES = [DEVICE.CUDA, DEVICE.ROCM]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
    QUANT_TYPE = "tetra_triton"

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        """Validate the Triton and accelerator prerequisites once per process."""

        if tetra_triton_forward is None:
            return False, ImportError("Tetra Triton requires the `triton` package.")
        if not torch.cuda.is_available():
            return False, RuntimeError("Tetra Triton requires a CUDA or ROCm GPU.")
        return True, None

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("backend", BACKEND.TETRA_TRITON)
        super().__init__(*args, **kwargs)
        self._triton_index = None
        self._triton_index_device = None

    def _kernel_index_tables(self):
        """Return the 32-wide section/coordinate maps for the current device."""

        device = self.codes.device
        if self._triton_index is None or self._triton_index_device != device:
            self._triton_index = _kernel_index_tensors(self._get_tables(), device)
            self._triton_index_device = device
        return self._triton_index

    def clear_weight_cache(self) -> None:
        """No decoded-weight cache is retained; the kernel decodes on the fly."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)

        # Very wide rows (a padded width above ``MAX_KP``) take the portable
        # decoder: the fused kernel's whole-row rotation would compile for
        # many minutes at that size.  Both paths keep the same packed
        # checkpoint and neither retains a dense weight after the forward.
        if tetra_triton_supported is None or not tetra_triton_supported(self.in_features):
            return super().forward(x)

        flat = x.reshape(-1, self.in_features).contiguous()
        out = tetra_triton_forward(
            flat,
            self.codes,
            self.row_scales,
            self.gain_centroids,
            getattr(self, "tail", None),
            self.rotation_signs,
            self.rotation_small,
            getattr(self, "bias", None),
            self._get_tables(),
            self._kernel_index_tables(),
            self.out_features,
        )
        out = out.reshape(*x.shape[:-1], self.out_features)
        if self.adapter is not None:
            out = self.adapter.apply(x=x, out=out)
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={getattr(self, 'bias', None) is not None}, nblocks={self.nblocks}, "
            f"tail={self.tail_len}, backend=tetra_triton"
        )
