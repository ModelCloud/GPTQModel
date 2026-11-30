# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Portable SINQ inference kernel.

The checkpoint stores ordinary GPTQ-shaped ``qweight`` / ``qzeros`` /
``scales`` / ``g_idx`` tensors plus one input-channel ``sinq_scale``.  The
stored packed weight already contains SINQ's output-row scale, so the forward
applies only the input-column scale to activations before the shared GPTQ
Torch decode.
"""

from __future__ import annotations

import torch

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD, SINQ_SUPPORTED_GROUP_SIZES
from ...utils.backend import BACKEND
from ._checkpoint_layout import TensorRule, gptq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from .torch import TorchLinear


class SinqLinear(TorchLinear):
    """SINQ weight-only linear backed by the portable GPTQ Torch decoder."""

    SUPPORTS_BACKENDS = [BACKEND.GPTQ_TORCH]
    SUPPORTS_METHODS = [METHOD.SINQ]
    SUPPORTS_FORMATS = {FORMAT.SINQ: 20}
    SUPPORTS_BITS = [2, 3, 4, 8]
    SUPPORTS_GROUP_SIZE = list(SINQ_SUPPORTED_GROUP_SIZES)
    SUPPORTS_DESC_ACT = [False]
    SUPPORTS_SYM = [False]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_PARTIAL_GROUPS = True
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [1]

    SUPPORTS_DEVICES = [DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM]
    SUPPORTS_CPU_OFFLOAD = True
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16]

    REQUIRES_FORMAT_V2 = True
    QUANT_TYPE = "sinq"

    PACK_ARGS = ("scales", "zeros", "g_idx", "s_extra")
    CHECKPOINT_REQUIRED_BUFFERS = ("qweight", "scales", "qzeros", "sinq_scale")
    MODEL_DTYPE_BUFFERS = ("bias", "sinq_scale")

    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = (
        "The first SINQ version keeps the portable Torch decode and does not "
        "opt into static-cache auto-compile; no compiled-generation win has "
        "been established for this path."
    )

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        rules = gptq_tensor_rules(module_config)
        rules["sinq_scale"] = TensorRule.fixed(
            (int(module_config["in_features"]),),
            (torch.float16, torch.bfloat16, torch.float32),
        )
        return rules

    def __init__(
        self,
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        format=None,
        **kwargs,
    ):
        requested_dtype = kwargs.get("dtype")
        super().__init__(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            adapter=adapter,
            register_buffers=register_buffers,
            format=format,
            **kwargs,
        )
        scale_dtype = requested_dtype or self.bias_dtype
        if scale_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            scale_dtype = torch.float16
        self.register_buffer(
            "sinq_scale",
            torch.ones(self.in_features, dtype=scale_dtype),
            persistent=True,
        )

    @torch.no_grad()
    @torch.inference_mode(False)
    def pack(
        self,
        linear,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor,
        block_in: int = 8192,
        workers: int = 1,
        s_extra: torch.Tensor | None = None,
    ):
        """Pack GPTQ-shaped tensors and the per-input-channel SINQ scale."""

        if s_extra is None:
            raise ValueError(
                "SinqLinear.pack requires `s_extra` (the per-input-channel "
                "SINQ scale). Pass `q_scales_extra` through `pack_module` or "
                "`scales_extra` through `hf_pack_layer`."
            )
        scale = torch.as_tensor(s_extra, dtype=torch.float32, device="cpu").reshape(-1)
        if scale.numel() != self.in_features:
            raise ValueError(
                "SinqLinear.pack: `s_extra` must have one value per input "
                f"feature ({self.in_features}), got {scale.numel()}."
            )
        if not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
            raise ValueError("SinqLinear.pack: `s_extra` must be finite and positive.")

        # Packing runs on CPU. Callers such as a direct quantizer handoff may
        # still hold the affine tensors on the quantization device, so move
        # every operand before either packer allocates its CPU intermediates.
        scales = scales.detach().to(device="cpu")
        zeros = zeros.detach().to(device="cpu")
        g_idx = g_idx.detach().to(device="cpu")

        # The shared block packer is the fastest path, but it requires both
        # matrix axes to be 32-aligned. SINQ's GPTQ-shaped layout itself only
        # needs the input axis for 2/4/8-bit words, and the original packer
        # handles a partial final word. Keep the fast path for common model
        # shapes and fall back for a non-32-aligned output width.
        if self.in_features % 32 == 0 and self.out_features % 32 == 0:
            super().pack(
                linear=linear,
                scales=scales,
                zeros=zeros,
                g_idx=g_idx,
                block_in=block_in,
                workers=workers,
            )
        else:
            self.pack_original(
                linear=linear,
                scales=scales,
                zeros=zeros,
                g_idx=g_idx,
            )

        target_dtype = getattr(getattr(linear, "weight", None), "dtype", None)
        if target_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            target_dtype = self.bias_dtype
        self.register_buffer(
            "sinq_scale",
            scale.to(dtype=target_dtype),
            persistent=True,
        )

    def forward(self, x: torch.Tensor):
        """Apply the input-column scale before the packed GPTQ GEMM."""

        scale = self.sinq_scale
        if scale is None or scale.numel() != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__}: `sinq_scale` is missing or has the wrong "
                "length; reload the checkpoint or repack the layer."
            )
        if scale.dtype != x.dtype:
            scale = scale.to(dtype=x.dtype)
        return super().forward(x * scale)

    def effective_weight(self, num_itr: int = 1, dtype: torch.dtype | None = None):
        """Reconstruct the full weight, including the input-column scale."""

        if dtype is None:
            dtype = self.sinq_scale.dtype
        weight = super().dequantize_weight(num_itr=num_itr, dtype=dtype)
        scale = self.sinq_scale
        if scale.dtype != weight.dtype:
            scale = scale.to(dtype=weight.dtype)
        return weight * scale.unsqueeze(-1)


__all__ = ["SinqLinear"]
