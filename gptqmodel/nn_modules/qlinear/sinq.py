# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Portable SINQ inference kernel.

The checkpoint stores ordinary GPTQ-shaped ``qweight`` / ``qzeros`` /
``scales`` / ``g_idx`` tensors plus one input-channel ``sinq_scale``.  The
stored affine scale already includes SINQ's output-row scale. The forward
folds the input-column scale into the Torch decode for the wide reduction.
"""

from __future__ import annotations

import torch

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD, SINQ_SUPPORTED_GROUP_SIZES
from ...utils.backend import BACKEND
from ._checkpoint_layout import TensorRule, gptq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._g_idx import canonical_g_idx
from ._numerics import linear_wide_bias
from .torch import TorchLinear


def validate_sinq_scale(scale: torch.Tensor, in_features: int, name: str) -> None:
    if scale.shape != (in_features,) or scale.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"{name} must be an FP16, BF16 or FP32 vector of length {in_features}.")
    if not bool((torch.isfinite(scale) & (scale > 0)).all()):
        raise ValueError(f"{name} values must be finite and positive.")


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
    CHECKPOINT_EXACT_DTYPE_BUFFERS = ("bias", "sinq_scale")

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
        if format not in (None, FORMAT.SINQ):
            raise ValueError(f"SinqLinear requires the SINQ checkpoint format, got {format!r}.")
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
            format=FORMAT.SINQ,
            **kwargs,
        )
        self.register_buffer(
            "sinq_scale",
            torch.ones(self.in_features, dtype=torch.float32),
            persistent=True,
        )

    @torch.no_grad()
    @torch.inference_mode(False)
    def pack(
        self,
        linear,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor | None = None,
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
        validate_sinq_scale(scale, self.in_features, "SinqLinear.pack s_extra")

        # Packing runs on CPU. Callers such as a direct quantizer handoff may
        # still hold the affine tensors on the quantization device, so move
        # every operand before either packer allocates its CPU intermediates.
        scales = scales.detach().to(device="cpu")
        zeros = zeros.detach().to(device="cpu")
        if g_idx is None:
            # `group_size=-1` means one group spanning every input channel.
            # Derive the canonical mapping instead of dividing by the raw
            # sentinel: `arange // -1` yields negative group indices, which
            # address the wrong scale row. The base constructor normally
            # normalizes the sentinel, but a caller or an older runtime can
            # still set the raw value on the module.
            if self.group_size == -1:
                self.group_size = self.in_features
            g_idx = canonical_g_idx(
                self.in_features,
                self.group_size,
                device="cpu",
                dtype=torch.int32,
            )
        else:
            g_idx = g_idx.detach().to(device="cpu")

        # The shared block packer is the fastest path, but it requires both
        # matrix axes to be 32-aligned. SINQ's GPTQ-shaped layout can store
        # partial final words on either axis for 2/4/8-bit weights. Use the
        # original packer for those widths.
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

        self.register_buffer("sinq_scale", scale.clone(), persistent=True)

    def post_init(self):
        validate_sinq_scale(self.sinq_scale, self.in_features, f"{self.name}.sinq_scale")
        super().post_init()

    def forward(self, x: torch.Tensor):
        """Reduce with the fully reconstructed weight and round once."""

        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"SinqLinear expected {self.in_features} input features, got shape {tuple(x.shape)}."
            )
        scale = self.sinq_scale
        if scale is None or scale.numel() != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__}: `sinq_scale` is missing or has the wrong "
                "length; reload the checkpoint or repack the layer."
            )
        # A scaled activation can overflow even when the final dot product
        # fits. Fold the column scale into the temporary decoded weight and
        # add bias in the wide reduction.
        return linear_wide_bias(x, self.effective_weight().T.to(device=x.device), self.bias)

    def effective_weight(self, num_itr: int = 1, dtype: torch.dtype | None = None):
        """Reconstruct the weight and fold the column scale before any cast."""

        decode_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        weight = self.dequantize_weight(num_itr=num_itr, dtype=decode_dtype)
        scale = self.sinq_scale.to(device=weight.device, dtype=weight.dtype)
        weight.mul_(scale.unsqueeze(-1))
        return weight if dtype is None else weight.to(dtype=dtype)


__all__ = ["SinqLinear"]
