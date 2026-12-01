# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Portable SINQ inference kernel.

The checkpoint stores ordinary GPTQ-shaped ``qweight`` / ``qzeros`` /
``scales`` / ``g_idx`` tensors plus one input-channel ``sinq_scale``.  The
stored affine scale already includes SINQ's output-row scale. The uniform
affine forward decodes in the activation dtype when the scale-folded weight
fits it; NF4/NF3 keep the FP32 dense codebook decode. A single-token uniform
forward reuses the fused GPTQ GEMV with the column scale applied inside its
FP32 accumulation.
"""

from __future__ import annotations

import math

import torch
import transformers
from torch.nn.modules.conv import _ConvNd

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD, SINQ_SUPPORTED_GROUP_SIZES
from ...quantization.sinq import codebook_tensor, normalize_sinq_codebook
from ...utils.backend import BACKEND
from ...utils.torch import dynamo_is_compiling
from ._checkpoint_layout import TensorRule, gptq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._decode_dtype import decode_dtype_for_scales
from ._g_idx import canonical_g_idx
from ._numerics import linear_wide_bias
from ._runtime_cache import tensor_cache_key
from .torch import TorchLinear


def validate_sinq_scale(scale: torch.Tensor, in_features: int, name: str) -> None:
    if scale.shape != (in_features,) or scale.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"{name} must be an FP16, BF16 or FP32 vector of length {in_features}.")
    if not bool((torch.isfinite(scale) & (scale > 0)).all()):
        raise ValueError(f"{name} values must be finite and positive.")


def validate_sinq_zero(
    zero: torch.Tensor,
    num_groups: int,
    out_features: int,
    name: str,
) -> None:
    if zero.shape != (num_groups, out_features) or zero.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError(
            f"{name} must be an FP16, BF16 or FP32 tensor of shape "
            f"({num_groups}, {out_features})."
        )
    if not bool(torch.isfinite(zero).all()):
        raise ValueError(f"{name} values must be finite.")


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
    CHECKPOINT_EXACT_DTYPE_BUFFERS = ("bias", "sinq_scale", "sinq_zero")

    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = (
        "The first SINQ version keeps the portable Torch decode and does not "
        "opt into static-cache auto-compile; no compiled-generation win has "
        "been established for this path."
    )
    _SINQ_FOLD_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        rules = gptq_tensor_rules(module_config)
        rules["sinq_scale"] = TensorRule.fixed(
            (int(module_config["in_features"]),),
            (torch.float16, torch.bfloat16, torch.float32),
        )
        options = module_config.get("options") or {}
        if isinstance(options, (list, tuple)):
            options = dict(options)
        codebook = normalize_sinq_codebook(options.get("codebook", "uniform"))
        if codebook != "uniform":
            in_features = int(module_config["in_features"])
            out_features = int(module_config["out_features"])
            group_size = module_config.get("group_size")
            groups = (
                1
                if group_size in (None, -1)
                else math.ceil(in_features / int(group_size))
            )
            rules["sinq_zero"] = TensorRule.fixed(
                (groups, out_features),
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
        codebook: str = "uniform",
        **kwargs,
    ):
        if format not in (None, FORMAT.SINQ):
            raise ValueError(f"SinqLinear requires the SINQ checkpoint format, got {format!r}.")
        codebook = normalize_sinq_codebook(codebook)
        if codebook == "nf4" and bits != 4:
            raise ValueError(f"SinqLinear: codebook='nf4' requires bits=4, got {bits}.")
        if codebook == "nf3" and bits != 3:
            raise ValueError(f"SinqLinear: codebook='nf3' requires bits=3, got {bits}.")
        self.codebook = codebook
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
        self._sinq_fold_fit_cache = None
        self._sinq_fold_fit_key = None
        self.register_buffer(
            "sinq_scale",
            torch.ones(self.in_features, dtype=torch.float32),
            persistent=True,
        )
        if self.codebook != "uniform":
            groups = math.ceil(self.in_features / self.group_size)
            self.register_buffer(
                "sinq_zero",
                torch.zeros((groups, self.out_features), dtype=torch.float32),
                persistent=True,
            )

    def checkpoint_required_buffers(self):
        required = super().checkpoint_required_buffers()
        if self.codebook != "uniform" and "sinq_zero" not in required:
            required = required + ("sinq_zero",)
        return required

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

        if self.codebook == "uniform":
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
        else:
            self._pack_codebook(
                linear=linear,
                scales=scales,
                zeros=zeros,
                g_idx=g_idx,
                block_in=block_in,
                workers=workers,
            )

        self.register_buffer("sinq_scale", scale.clone(), persistent=True)

    def _codebook_codes(
        self,
        linear,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Recover the NF4/NF3 level index from the quantizer's replay weight."""

        weight = linear.weight.detach()
        if isinstance(linear, _ConvNd):
            weight = weight.flatten(1)
        if isinstance(linear, transformers.pytorch_utils.Conv1D):
            weight = weight.T
        weight = weight.to(device=scales.device, dtype=torch.float32)
        scales = scales.detach().to(device=scales.device, dtype=torch.float32)
        zeros = zeros.detach().to(device=scales.device, dtype=torch.float32).T
        scales = scales.T
        g_idx = g_idx.detach().to(device=scales.device, dtype=g_idx.dtype)
        levels = codebook_tensor(
            self.codebook,
            device=scales.device,
            dtype=torch.float32,
        )
        out_features, in_features = weight.shape
        codes = torch.empty(
            (out_features, in_features),
            dtype=torch.int32,
            device=scales.device,
        )
        chunk = max(1, (4 << 20) // max(out_features * levels.numel(), 1))
        for start in range(0, in_features, chunk):
            stop = min(start + chunk, in_features)
            group = g_idx[start:stop].long()
            step = scales[group]
            zero = zeros[group]
            normalized = weight[:, start:stop].T / step + zero
            codes[:, start:stop] = (
                normalized.unsqueeze(-1).sub(levels).abs().argmin(dim=-1)
            ).T.to(torch.int32)
        return codes

    def _pack_codebook(
        self,
        *,
        linear,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor,
        block_in: int,
        workers: int,
    ) -> None:
        """Pack explicit codebook indices instead of re-deriving an affine grid."""

        codes = self._codebook_codes(linear, scales, zeros, g_idx)
        packed_source = torch.nn.Linear(
            self.in_features,
            self.out_features,
            bias=False,
            dtype=torch.float32,
        )
        with torch.no_grad():
            packed_source.weight.copy_(codes.to(torch.float32))
        if getattr(linear, "bias", None) is not None:
            packed_source.bias = torch.nn.Parameter(linear.bias.detach().clone())

        ones = torch.ones_like(scales, dtype=torch.float32, device="cpu")
        zero_codes = torch.zeros_like(ones, dtype=torch.int32)
        if self.in_features % 32 == 0 and self.out_features % 32 == 0:
            super().pack(
                linear=packed_source,
                scales=ones,
                zeros=zero_codes,
                g_idx=g_idx,
                block_in=block_in,
                workers=workers,
            )
        else:
            self.pack_original(
                linear=packed_source,
                scales=ones,
                zeros=zero_codes,
                g_idx=g_idx,
            )

        from . import _scales_for_storage

        real_scales = scales.detach().to(device="cpu", dtype=torch.float32).T.contiguous()
        real_zero = zeros.detach().to(device="cpu", dtype=torch.float32).T.contiguous()
        self.register_buffer(
            "scales",
            _scales_for_storage(real_scales, name=f"{self.name}.scales"),
        )
        self.register_buffer("sinq_zero", real_zero)

    def post_init(self):
        validate_sinq_scale(self.sinq_scale, self.in_features, f"{self.name}.sinq_scale")
        if self.codebook != "uniform":
            validate_sinq_zero(
                self.sinq_zero,
                math.ceil(self.in_features / self.group_size),
                self.out_features,
                f"{self.name}.sinq_zero",
            )
        super().post_init()
        self._ensure_sinq_decode_fit()

    def _ensure_sinq_decode_fit(self) -> None:
        """Build the scale-folded range answers on first use or a scale change."""

        if self.codebook != "uniform":
            # A codebook decodes ``levels[code] - sinq_zero``; the affine span
            # below bounds integer codes, not codebook levels plus an offset.
            # Keep the FP32 dense decode for NF4/NF3.
            self._sinq_fold_fit_cache = {}
            return
        scales = getattr(self, "scales", None)
        column = getattr(self, "sinq_scale", None)
        capturing = (
            scales is not None
            and scales.device.type == "cuda"
            and torch.cuda.is_current_stream_capturing()
        )
        if dynamo_is_compiling() or capturing:
            return
        key = (tensor_cache_key(scales), tensor_cache_key(column))
        if self._sinq_fold_fit_cache is not None and self._sinq_fold_fit_key == key:
            return
        self._sinq_fold_fit_key = key
        if scales is None or column is None:
            self._sinq_fold_fit_cache = {}
            return
        if scales.numel() == 0 or scales.device.type == "meta":
            self._sinq_fold_fit_cache = dict.fromkeys(self._SINQ_FOLD_DTYPES, True)
            return
        magnitude = scales.detach().abs()
        largest = magnitude.amax()
        smallest = magnitude.masked_fill(magnitude <= 0, float("inf")).amin()
        smallest = torch.where(
            torch.isfinite(smallest), smallest, torch.zeros_like(smallest)
        )
        column_magnitude = column.detach().abs()
        column_largest = column_magnitude.amax()
        column_smallest = column_magnitude.amin()
        self._sinq_fold_fit_cache = {
            dtype: self._sinq_folded_weight_fits(
                dtype, largest, smallest, column_largest, column_smallest
            )
            for dtype in self._SINQ_FOLD_DTYPES
        }

    def _sinq_folded_weight_fits(
        self,
        dtype: torch.dtype,
        largest: torch.Tensor,
        smallest: torch.Tensor,
        column_largest: torch.Tensor,
        column_smallest: torch.Tensor,
    ) -> bool:
        """Whether ``(code - zero) * scales * sinq_scale`` stays in ``dtype``.

        ``largest``/``smallest`` are the extreme affine scales and
        ``column_largest``/``column_smallest`` the extreme column scales. The
        affine scale bounds a decoded weight at ``(2**bits - 1) * |scale|``;
        folding the column scale multiplies that bound per input channel.
        """

        span = (1 << self.bits) - 1
        largest_d = largest.to(dtype)
        smallest_d = smallest.to(dtype)
        column_largest_d = column_largest.to(dtype)
        column_smallest_d = column_smallest.to(dtype)
        # The column scale itself must survive the cast: an overflowing or
        # flushed column would corrupt every weight in that input channel.
        if not bool(
            column_largest_d.isfinite()
            and not (column_smallest > 0 and column_smallest_d == 0)
        ):
            return False
        folded_largest = largest_d * column_largest_d
        folded_smallest = smallest_d * column_smallest_d
        return bool(
            folded_largest.isfinite()
            and (folded_largest * span).isfinite()
            and not (smallest > 0 and folded_smallest == 0)
        )

    def _sinq_decode_fit(self, dtype: torch.dtype) -> bool:
        self._ensure_sinq_decode_fit()
        cache = self._sinq_fold_fit_cache
        return bool(cache is not None and cache.get(dtype, False))

    def _forward_decode_dtype(self, activation_dtype: torch.dtype) -> torch.dtype:
        """Decode in the activation dtype when the folded weight still fits it.

        The dense fallback narrows the reconstructed weight to the activation
        dtype anyway. SINQ additionally multiplies every input column by
        ``sinq_scale``, so the activation dtype is only safe when the folded
        weight stays finite there; an overflowing fold keeps the wide decode
        and the wide reduction (#5606, #5740).
        """

        if self.codebook != "uniform":
            # Codebook levels plus ``sinq_zero`` are outside the affine span
            # bound, so the codebook decoder always keeps the FP32 dense path.
            return torch.float32
        decode_dtype = super()._forward_decode_dtype(activation_dtype)
        if self._sinq_decode_fit(decode_dtype):
            return decode_dtype
        for candidate in (torch.float32, torch.float64):
            if self._sinq_decode_fit(candidate):
                return candidate
        return torch.float64

    def dequantize_weight(self, num_itr: int = 1, dtype: torch.dtype | None = None):
        if self.codebook == "uniform":
            return super().dequantize_weight(num_itr=num_itr, dtype=dtype)
        if num_itr != 1:
            raise NotImplementedError(
                "SINQ NF4/NF3 checkpoints use a single contiguous group layout."
            )
        return self._dequantize_codebook_weight(
            self._unpack_weight_codes(),
            dtype=dtype,
        )

    def optimize(self, *args, **kwargs):
        """Keep the codebook decoder; the compiled path is affine-only."""

        if self.codebook != "uniform":
            self.optimized = True
            return None
        super().optimize(*args, **kwargs)
        return None

    def _dequantize_codebook_weight(
        self,
        codes: torch.Tensor,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if codes.shape[0] > self.in_features:
            codes = codes[: self.in_features]
        if dtype is None:
            dtype = decode_dtype_for_scales(self.scales, self.bits)
        device = codes.device
        levels = codebook_tensor(self.codebook, device=device, dtype=dtype)
        scales = self.scales.to(device=device, dtype=dtype)
        zero = self.sinq_zero.to(device=device, dtype=dtype)
        g_idx = self.g_idx.to(device=device).long()
        indices = codes.to(torch.int64).clamp_(0, levels.numel() - 1)
        return (levels[indices] - zero[g_idx]) * scales[g_idx]

    def forward(self, x: torch.Tensor):
        """Decode safely and round the output once."""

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
        # The fused single-token path applies the column scale to the
        # activation in FP32. The dense fallback folds it into the decoded
        # weight so a scaled activation cannot overflow before the reduction.
        flat_x = x.reshape(-1, x.shape[-1])
        if (
            self.codebook == "uniform"
            and flat_x.shape[0] == 1
            and self._can_use_rocm_gemv(flat_x)
        ):
            # The fused GEMV applies ``sinq_scale`` to the activation inside
            # its FP32 accumulation, so a single-token decode does not
            # materialize the reconstructed weight at all.
            from ..triton_utils.gptq_gemv import gptq_gemv

            out_dtype = self._fused_bias_out_dtype(flat_x)
            out = gptq_gemv(
                flat_x,
                self.qweight,
                self.scales,
                self.qzeros,
                self.g_idx,
                out_dtype=out_dtype,
                bits=self.bits,
                column_scale=self.sinq_scale,
            )
            out = self._apply_fused_bias(out, flat_x, wide=out_dtype is not None)
            return out.reshape(x.shape[:-1] + (self.out_features,))
        decode_dtype = self._forward_decode_dtype(x.dtype)
        weight = self.effective_weight(dtype=decode_dtype)
        return linear_wide_bias(x, weight.T.to(device=x.device), self.bias)

    def effective_weight(self, num_itr: int = 1, dtype: torch.dtype | None = None):
        """Reconstruct the weight and fold the column scale before any cast."""

        decode_dtype = torch.float32 if dtype is None else dtype
        weight = self.dequantize_weight(num_itr=num_itr, dtype=decode_dtype)
        scale = self.sinq_scale.to(device=weight.device, dtype=weight.dtype)
        weight.mul_(scale.unsqueeze(-1))
        if dtype is not None and weight.dtype != dtype:
            weight = weight.to(dtype=dtype)
        return weight


__all__ = ["SinqLinear"]
