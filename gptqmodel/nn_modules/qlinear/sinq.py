# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Portable SINQ inference kernel.

The checkpoint stores ordinary GPTQ-shaped ``qweight`` / ``qzeros`` /
``scales`` / ``g_idx`` tensors plus one input-column ``sinq_scale``.  The
stored affine scale already includes SINQ's output-row scale. The 1D affine
forward passes the column scale into the shared GPTQ Torch fast paths (fused
GEMV, small-M GEMM and streaming decoder); 2D tiling and the codebook paths
fold it into the dense wide reduction.

With one-dimensional tiling ``sinq_scale`` is ``[in_features]``. With
two-dimensional tiling it is ``[ceil(out_features / group_size),
in_features]`` and each row block uses its own input-column scale.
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
from ._checkpoint_layout import TensorRule, _effective_group_size, gptq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._decode_dtype import decode_dtype_for_scales
from ._g_idx import canonical_g_idx
from ._numerics import linear_wide_bias
from .torch import TorchLinear


def validate_sinq_scale(
    scale: torch.Tensor,
    in_features: int,
    name: str,
    *,
    out_features: int | None = None,
    tile_rows: int | None = None,
) -> None:
    """Validate a 1D or 2D SINQ column scale against the layer geometry."""

    if not isinstance(scale, torch.Tensor) or scale.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError(
            f"{name} must be an FP16, BF16 or FP32 tensor, got "
            f"{getattr(scale, 'dtype', type(scale).__name__)}."
        )
    if scale.ndim == 1:
        expected = (in_features,)
    elif scale.ndim == 2:
        if out_features is None or tile_rows is None or int(tile_rows) <= 0:
            raise ValueError(
                f"{name} is a 2D SINQ column scale, but the layer geometry is unknown."
            )
        expected = (math.ceil(int(out_features) / int(tile_rows)), in_features)
    else:
        raise ValueError(f"{name} must be a 1D or 2D tensor.")
    if tuple(scale.shape) != expected:
        raise ValueError(f"{name} must have shape {expected}, got {tuple(scale.shape)}.")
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
    CHECKPOINT_EXACT_DTYPE_BUFFERS = ("scales", "bias", "sinq_scale", "sinq_zero")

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
        in_features = int(module_config["in_features"])
        options = module_config.get("options") or {}
        if not isinstance(options, dict):
            options = dict(options)
        tiling_mode = str(options.get("tiling_mode", "1d")).strip().lower()
        if tiling_mode == "2d":
            tile_rows = _effective_group_size(
                in_features, module_config.get("group_size")
            )
            shape = (
                math.ceil(int(module_config["out_features"]) / tile_rows),
                in_features,
            )
        else:
            shape = (in_features,)
        rules["sinq_scale"] = TensorRule.fixed(
            shape,
            (torch.float16, torch.bfloat16, torch.float32),
        )
        codebook = normalize_sinq_codebook(options.get("codebook", "uniform"))
        if codebook != "uniform":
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
        tiling_mode: str = "1d",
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
        tiling_mode = str(tiling_mode).strip().lower()
        if tiling_mode not in ("1d", "2d"):
            raise ValueError(
                f"SinqLinear requires tiling_mode '1d' or '2d', got {tiling_mode!r}."
            )
        self.tiling_mode = tiling_mode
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
        if self.tiling_mode == "2d":
            initial_scale = torch.ones(
                (math.ceil(self.out_features / self.sinq_tile_rows), self.in_features),
                dtype=torch.float32,
            )
        else:
            initial_scale = torch.ones(self.in_features, dtype=torch.float32)
        self.register_buffer(
            "sinq_scale",
            initial_scale,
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

    @property
    def sinq_tile_rows(self) -> int:
        """Output rows covered by one 2D tile (``group_size`` for SINQ)."""

        group_size = self.group_size
        return self.in_features if group_size is None or group_size <= 0 else int(group_size)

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
        scale = torch.as_tensor(s_extra, dtype=torch.float32, device="cpu")
        if self.tiling_mode == "2d":
            expected = (
                math.ceil(self.out_features / self.sinq_tile_rows)
                * self.in_features
            )
            if scale.numel() != expected:
                raise ValueError(
                    "SinqLinear.pack s_extra must contain "
                    f"{expected} values for 2D tiling, got {scale.numel()}."
                )
            scale = scale.reshape(
                math.ceil(self.out_features / self.sinq_tile_rows),
                self.in_features,
            )
        else:
            if scale.numel() != self.in_features:
                raise ValueError(
                    "SinqLinear.pack s_extra must contain "
                    f"{self.in_features} values, got {scale.numel()}."
                )
            scale = scale.reshape(self.in_features)
        validate_sinq_scale(
            scale,
            self.in_features,
            "SinqLinear.pack s_extra",
            out_features=self.out_features,
            tile_rows=self.sinq_tile_rows,
        )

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
        validate_sinq_scale(
            self.sinq_scale,
            self.in_features,
            f"{self.name}.sinq_scale",
            out_features=self.out_features,
            tile_rows=self.sinq_tile_rows,
        )
        expected_dim = 2 if self.tiling_mode == "2d" else 1
        if self.sinq_scale.ndim != expected_dim:
            raise ValueError(
                f"{self.name}.sinq_scale must be {expected_dim}D for "
                f"tiling_mode={self.tiling_mode!r}, got shape "
                f"{tuple(self.sinq_scale.shape)}."
            )
        if self.codebook != "uniform":
            validate_sinq_zero(
                self.sinq_zero,
                math.ceil(self.in_features / self.group_size),
                self.out_features,
                f"{self.name}.sinq_zero",
            )
        super().post_init()
        # SINQ is inference-only; the Triton/fused gates and the streaming
        # decoder are eval-mode paths. A freshly packed module otherwise stays
        # in the constructor's training mode until the loader calls eval().
        self.eval()

    def clear_weight_cache(self):
        # The scaled-range answer depends on both the stored affine scales and
        # the input-column scale, so refresh it with the other decode caches.
        self._sinq_scaled_fit_cache = {}
        self._sinq_dispatch_cache = None
        super().clear_weight_cache()

    def _input_channel_scale(self):
        """Return the Sinkhorn input-column scale for the 1D affine path."""

        if self.codebook != "uniform" or self.sinq_scale.ndim != 1:
            # The fused/streaming scale argument is one value per input
            # channel; 2D tiling varies it per output-row block.
            return None
        return self.sinq_scale

    def _decoded_weight_fits(self, activation_dtype: torch.dtype) -> bool:
        """Whether the *scaled* weight fits the activation dtype.

        The fused GEMV/GEMM kernels and the streaming decoder round the
        decoded weight once to the activation dtype. SINQ's column multiplier
        is not part of the stored affine scale, so the base range answer alone
        would admit a scaled weight that overflows that dtype.
        """

        if not super()._decoded_weight_fits(activation_dtype):
            return False
        if self.codebook != "uniform":
            # The codebook decoder reconstructs wide and never stages a tile
            # in the activation dtype.
            return True
        return self._scaled_decode_fits(activation_dtype)

    def _scaled_decode_fits(self, activation_dtype: torch.dtype) -> bool:
        if activation_dtype not in (torch.float16, torch.bfloat16):
            return True
        cache = getattr(self, "_sinq_scaled_fit_cache", None)
        if cache is None:
            cache = self._sinq_scaled_fit_cache = {}
        if activation_dtype in cache:
            return cache[activation_dtype]

        scale = getattr(self, "sinq_scale", None)
        scales = getattr(self, "scales", None)
        if (
            scale is None
            or scales is None
            or scale.ndim not in (1, 2)
            or scale.shape[-1] != self.in_features
            or scale.device.type == "meta"
            or scales.device.type == "meta"
        ):
            fits = False
        else:
            limit = torch.finfo(activation_dtype).max
            scale_max = float(scale.detach().to(torch.float32).abs().amax())
            weight_max = float(scales.detach().to(torch.float32).abs().amax())
            # Uniform SINQ stores unsigned GPTQ codes, so |code - zero| is at
            # most maxq. This bounds every weight the fused/streaming paths
            # would round into the activation dtype. A 2D scale's maximum is a
            # conservative bound over all output-row blocks.
            bound = scale_max * weight_max * float(self.maxq)
            fits = math.isfinite(bound) and bound <= limit
        cache[activation_dtype] = fits
        return fits

    def _fused_dispatch(self, x: torch.Tensor) -> tuple[bool, bool]:
        """Return the fused GEMV/GEMM decisions for this activation signature.

        A decode loop calls the same layer with the same shape and dtype on
        every token, so re-running the full gate list per token is pure
        dispatch overhead. The module state that feeds the gates is frozen
        after ``post_init``; ``clear_weight_cache`` invalidates the entry on a
        load, move or training transition.
        """

        if self.codebook != "uniform" or self.sinq_scale.ndim != 1:
            # The codebook decoder is a Torch gather; no affine fused kernel
            # understands its index layout. A 2D column scale varies per
            # output-row block, which the 1D fused scale argument cannot
            # represent.
            return False, False
        key = (
            x.shape,
            x.dtype,
            x.device,
            x.is_contiguous(),
            x.requires_grad,
            torch.is_grad_enabled(),
        )
        cached = getattr(self, "_sinq_dispatch_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        gemv = TorchLinear._can_use_rocm_gemv(self, x)
        gemm = False if gemv else TorchLinear._can_use_rocm_gemm(self, x)
        self._sinq_dispatch_cache = (key, (gemv, gemm))
        return gemv, gemm

    def _can_use_rocm_gemv(self, x: torch.Tensor) -> bool:
        return self._fused_dispatch(x)[0]

    def _can_use_rocm_gemm(self, x: torch.Tensor) -> bool:
        return self._fused_dispatch(x)[1]

    def _forward(self, x, out_shape):
        if self.codebook != "uniform" or self.sinq_scale.ndim != 1:
            # The affine fused/streaming decoders do not understand codebook
            # indices, and their input-column scale is one value per input
            # channel. Keep the portable gather and the wide reduction, which
            # applies a 2D scale per output-row block.
            return linear_wide_bias(
                x, self.effective_weight().T.to(device=x.device), self.bias
            ).reshape(out_shape)
        # SINQ checkpoints carry no online rotation; skip the identity
        # Hadamard transform and the eager-path indirection.
        if self._streaming_enabled and self._should_use_streaming(x):
            return self._forward_streaming(x, out_shape)
        return self._forward_eager(x, out_shape)

    def _should_use_streaming(self, x: torch.Tensor) -> bool:
        if self.codebook != "uniform" or self.sinq_scale.ndim != 1:
            return False
        return super()._should_use_streaming(x)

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
        """Reduce through the shared Torch fast paths."""

        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"SinqLinear expected {self.in_features} input features, got shape {tuple(x.shape)}."
            )
        scale = self.sinq_scale
        if scale is None or scale.shape[-1] != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__}: `sinq_scale` is missing or has the wrong "
                "length; reload the checkpoint or repack the layer."
            )
        out_shape = x.shape[:-1] + (self.out_features,)
        return self._forward(x.reshape(-1, x.shape[-1]), out_shape)

    def effective_weight(self, num_itr: int = 1, dtype: torch.dtype | None = None):
        """Reconstruct the weight and fold the column scale before any cast."""

        decode_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        weight = self.dequantize_weight(num_itr=num_itr, dtype=decode_dtype)
        scale = self.sinq_scale.to(device=weight.device, dtype=weight.dtype)
        if scale.ndim == 1:
            weight.mul_(scale.unsqueeze(-1))
        else:
            # ``dequantize_weight`` returns ``[in_features, out_features]``;
            # the 2D scale's rows are output-channel blocks.
            tile = self.sinq_tile_rows
            out_features = weight.shape[1]
            full_cols = (out_features // tile) * tile
            if full_cols:
                full_tiles = full_cols // tile
                block = weight.narrow(1, 0, full_cols)
                if block.is_contiguous():
                    block.view(weight.shape[0], full_tiles, tile).mul_(
                        scale[:full_tiles].T.unsqueeze(-1)
                    )
                else:
                    for row_tile in range(full_tiles):
                        start = row_tile * tile
                        weight[:, start:start + tile].mul_(
                            scale[row_tile].unsqueeze(-1)
                        )
            if full_cols < out_features:
                weight.narrow(1, full_cols, out_features - full_cols).mul_(
                    scale[full_cols // tile].unsqueeze(-1)
                )
        return weight if dtype is None else weight.to(dtype=dtype)


__all__ = ["SinqLinear"]
