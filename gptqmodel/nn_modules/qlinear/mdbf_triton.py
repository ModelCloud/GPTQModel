# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Triton-backed MDBF v1 inference (docs/mdbf-triton-kernel.md).

The packed sign and envelope buffers remain authoritative.  A Triton launch
decodes one factor at a time into local scratch, and the projection consumes
that scratch immediately.  FP16 activations use FP16 tensor-core operands with
an FP32 accumulator; BF16/FP32 activations and envelopes outside the FP16
range use the exact FP32 accumulation path.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ...models._const import DEVICE, PLATFORM
from ...quantization.config import FORMAT, METHOD
from ...quantization.mdbf_triton_kernel import (
    TRITON_AVAILABLE,
    mdbf_triton_decode,
    mdbf_triton_decode_pair,
    mdbf_triton_split_fp16,
)
from ...utils.backend import BACKEND
from . import empty_linear_output
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context
from .mdbf import MDBFLinear


class MDBFTritonLinear(MDBFLinear):
    """MDBF projection with Triton factor decode and FP32 accumulation."""

    SUPPORTS_BACKENDS = [BACKEND.MDBF_TRITON]
    SUPPORTS_METHODS = [METHOD.MDBF]
    SUPPORTS_FORMATS = {FORMAT.MDBF: 110}
    SUPPORTS_BITS = [1]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_COMPILE_EAGER_REASON = "MDBF Triton factor decode is launched eagerly."
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_DEVICES = [DEVICE.CUDA, DEVICE.ROCM]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

    QUANT_TYPE = "mdbf_triton"

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        if not TRITON_AVAILABLE:
            return False, ImportError("MDBF Triton inference requires the `triton` package.")
        if not torch.cuda.is_available():
            return False, RuntimeError("MDBF Triton inference requires a CUDA or ROCm GPU.")
        return True, None

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("backend", BACKEND.MDBF_TRITON)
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
        """Whether every decoded factor is guaranteed to fit in FP16.

        The bound uses the maximum row and rank envelope independently for each
        envelope term.  It is deliberately conservative: if the bound exceeds
        the finite FP16 range, the projection keeps the FP32 path.
        """

        if self._fp16_factor_safety is not None:
            return self._fp16_factor_safety

        limit = torch.finfo(torch.float16).max
        safe = True
        for path in range(self._recipe.paths):
            pairs = (
                (self.mdbf_u_row[path], self.mdbf_u_rank[path]),
                (self.mdbf_v_row[path], self.mdbf_v_rank[path]),
            )
            for row_envelopes, rank_envelopes in pairs:
                row_max = row_envelopes.abs().amax(dim=0).float()
                rank_max = rank_envelopes.abs().amax(dim=0).float()
                bound = (row_max * rank_max).sum()
                if not bool(torch.isfinite(bound)) or float(bound) > limit:
                    safe = False
                    break
            if not safe:
                break
        self._fp16_factor_safety = safe
        return safe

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
            output = torch.zeros(
                (rows.shape[0], self.out_features),
                dtype=torch.float32,
                device=x.device,
            )
            if x.dtype == torch.float16 and self._fp16_factors_safe():
                path_scale = None
                for path in range(self._recipe.paths):
                    right = mdbf_triton_decode_pair(
                        self.mdbf_v_signs[path],
                        self.mdbf_v_row[path],
                        self.mdbf_v_rank[path],
                    )
                    projected = torch.mm(rows, right[0], out_dtype=torch.float32)
                    torch.addmm(
                        projected,
                        rows,
                        right[1],
                        beta=1,
                        alpha=1,
                        out=projected,
                        out_dtype=torch.float32,
                    )
                    del right

                    projected_hi, projected_lo, scale = mdbf_triton_split_fp16(
                        projected, limit=32768.0
                    )
                    del projected

                    left = mdbf_triton_decode_pair(
                        self.mdbf_u_signs[path],
                        self.mdbf_u_row[path],
                        self.mdbf_u_rank[path],
                    )
                    if path_scale is not None:
                        output.mul_(scale / path_scale)
                    path_scale = scale
                    torch.addmm(
                        output,
                        projected_hi,
                        left[0].T,
                        beta=1,
                        alpha=1,
                        out=output,
                        out_dtype=torch.float32,
                    )
                    # Three terms recover the second product to roughly FP32
                    # precision; the omitted low*low term is below 1e-7.
                    torch.addmm(
                        output,
                        projected_lo,
                        left[0].T,
                        beta=1,
                        alpha=1,
                        out=output,
                        out_dtype=torch.float32,
                    )
                    torch.addmm(
                        output,
                        projected_hi,
                        left[1].T,
                        beta=1,
                        alpha=1,
                        out=output,
                        out_dtype=torch.float32,
                    )
                    del left, projected_hi, projected_lo
                if path_scale is not None:
                    output.div_(path_scale)
            else:
                rows = rows.float()
                for path in range(self._recipe.paths):
                    right = mdbf_triton_decode(
                        self.mdbf_v_signs[path],
                        self.mdbf_v_row[path],
                        self.mdbf_v_rank[path],
                        dtype=torch.float32,
                    )
                    projected = rows @ right
                    del right
                    left = mdbf_triton_decode(
                        self.mdbf_u_signs[path],
                        self.mdbf_u_row[path],
                        self.mdbf_u_rank[path],
                        dtype=torch.float32,
                    )
                    output.addmm_(projected, left.T)
                    del left, projected
            if self.bias is not None:
                output.add_(self.bias.float())

        return output.to(x.dtype).reshape(*x.shape[:-1], self.out_features)


__all__ = ["MDBFTritonLinear"]
