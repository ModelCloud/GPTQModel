# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 activation operands for native GPTQ INT4 weight checkpoints.

This backend uses two exact E2M1 planes for centered INT4 codes. Those planes
are a packed alternate layout of the native GPTQ qweight, so they may persist;
the saved checkpoint still retains native GPTQ qweight. The E4M3 operand used
by a mixed FP8 attention lane is an expansion of the same INT4 codes, so it is
materialized per forward and never cached on the module.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.activation_floatx import _nvfp4_mse_quantize_blocks, nvfp4_global_scale
from ...utils.backend import BACKEND
from . import PackableQuantLinear
from ._compile_support import COMPILE_LEVEL
from .w4a_floatx import W4AFP8Linear, unpack_int4_codes


#: Building the two packed E2M1 weight planes from native INT4 codes used to
#: materialize the whole layer through several FP32 and INT64 planes. Output
#: columns are independent, so bound the working set to this many weights and
#: copy each completed tile straight into its packed planes.
_NVFP4_WEIGHT_PACK_ELEMENTS = 4 * 1024 * 1024


#: The block-scale search works on full-size FP32 block copies and several
#: equally sized temporaries. Rows are independent, so the portable encoder
#: bounds that working set instead of materializing it for a whole prefill
#: batch. Small batches keep the single-pass path, where one extra allocation
#: is cheaper than several chunk launches.
_NVFP4_INPUT_DIRECT_ELEMENTS = 4 * 1024 * 1024
_NVFP4_INPUT_SCRATCH_BYTES = 16 * 1024 * 1024


def _fp4_codes(value: torch.Tensor) -> torch.Tensor:
    """Round to E2M1, nearest even; return the four bit code per scalar."""
    magnitude = value.float().abs().clamp(max=6.0)
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    for boundary, index, ties_up in (
        (0.25, 1, False), (0.75, 2, True), (1.25, 3, False),
        (1.75, 4, True), (2.5, 5, False), (3.5, 6, True), (5.0, 7, False),
    ):
        code = torch.where(magnitude >= boundary if ties_up else magnitude > boundary, index, code)
    return code | ((value < 0).to(torch.uint8) << 3)


def _fp4_balanced_codes(value: torch.Tensor) -> torch.Tensor:
    """Map balanced base-4 digits in ``[-2, 2]`` to E2M1 codes.

    The centered INT4 decomposition writes ``centered = 4 * high + low`` with
    ``low`` in ``[-2, 2]`` and ``high`` in ``[-2, 1]``.  Both are directly
    representable E2M1 magnitudes, so a small integer comparison replaces the
    INT64 index plane of the former whole-layer mapping.
    """
    magnitude = value.abs()
    code = torch.zeros_like(value, dtype=torch.uint8)
    code = torch.where(magnitude == 1, 2, code)
    code = torch.where(magnitude == 2, 4, code)
    return code | ((value < 0).to(torch.uint8) << 3)


def _pack_k(codes: torch.Tensor) -> torch.Tensor:
    if codes.shape[-2] % 2:
        raise ValueError("FP4 K dimension must be even.")
    packed = (codes[..., 0::2, :] | (codes[..., 1::2, :] << 4)).contiguous()
    return packed.view(torch.float4_e2m1fn_x2)


def _pack_last(codes: torch.Tensor) -> torch.Tensor:
    if codes.shape[-1] % 2:
        raise ValueError("FP4 K dimension must be even.")
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    return packed.view(torch.float4_e2m1fn_x2)


def _swizzle_scales(scales: torch.Tensor) -> torch.Tensor:
    """Map a [rows, K/16] E4M3 scale matrix to NVIDIA's 32x4x4 layout."""
    rows, cols = scales.shape
    padded_rows = (rows + 127) // 128 * 128
    padded_cols = (cols + 3) // 4 * 4
    padded = torch.zeros((padded_rows, padded_cols), device=scales.device, dtype=scales.dtype)
    padded[:rows, :cols] = scales
    return (
        padded.view(padded_rows // 128, 128, padded_cols // 4, 4)
        .permute(0, 2, 1, 3).reshape(-1, 4, 32, 4)
        .transpose(1, 2).reshape(-1, 32, 16).flatten().contiguous()
    )


def _encode_nvfp4_rows(
    x: torch.Tensor, scale: torch.Tensor, recipe: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack one bounded batch of activation rows into E2M1 codes and E4M3 scales."""

    blocks = x.float().reshape(x.shape[0], x.shape[1] // 16, 16)
    local, _values = _nvfp4_mse_quantize_blocks(blocks, scale, recipe)
    local = local.squeeze(-1)
    decoded = local.float() * scale
    codes = _fp4_codes(blocks / decoded[..., None]).reshape_as(x)
    return _pack_last(codes), local


def nvfp4_input(x: torch.Tensor, global_scale: torch.Tensor,
                recipe: str = "least_squares") -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-16 E4M3 scale optimization and packed E2M1 input."""
    if x.ndim != 2 or x.shape[1] % 128:
        raise ValueError("NVFP4 input expects [tokens, K] with K divisible by 128.")
    rows, width = x.shape
    scale = global_scale.float()
    if rows == 0:
        return (
            torch.empty((0, width // 2), dtype=torch.float4_e2m1fn_x2, device=x.device),
            torch.empty((0, width // 16), dtype=torch.float8_e4m3fn, device=x.device),
        )
    if rows * width <= _NVFP4_INPUT_DIRECT_ELEMENTS:
        return _encode_nvfp4_rows(x, scale, recipe)

    chunk_rows = max(1, _NVFP4_INPUT_SCRATCH_BYTES // max(1, width * 4))
    packed = torch.empty((rows, width // 2), dtype=torch.uint8, device=x.device)
    local = torch.empty((rows, width // 16), dtype=torch.float8_e4m3fn, device=x.device)
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        chunk_packed, chunk_local = _encode_nvfp4_rows(x[start:stop], scale, recipe)
        packed[start:stop].copy_(chunk_packed.view(torch.uint8))
        local[start:stop].copy_(chunk_local)
    return packed.view(torch.float4_e2m1fn_x2), local


class W4ANVFP4Linear(W4AFP8Linear):
    # Measured on GB10 (sm_121), torch 2.11.0+cu130: eager runs and an explicit
    # torch.cuda.graph capture succeeds, but dynamo fails on `data_ptr()` in
    # `_require_current_weights` and on `_scaled_mm_v2`: EAGER only.

    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.EAGER,
        backends=(BACKEND.GPTQ_W4A_NVFP4,),
        formats={FORMAT.GPTQ: 0, FORMAT.GPTQ_V2: 0},
        methods=(METHOD.GPTQ,),
        bits=(4,),
        group_sizes=(128,),
        desc_act=(False,),
        sym=(True,),
        in_features_divisible_by=(128,),
        out_features_divisible_by=(32,),
        devices=(DEVICE.CUDA,),
        platforms=(PLATFORM.LINUX,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16),
    )
    QUANT_TYPE = "w4a_nvfp4"
    # Block-scaled FP4 tensor cores are GB10 / SM 12.1 only in this release.
    # Override the parent's Ada+ FP8 floor: the FP8 lane of a mixed recipe may
    # run on Ada, but the NVFP4 operands may not.
    MIN_COMPUTE_CAPABILITY = (12, 1)
    HARDWARE_FEATURE = "NVFP4"
    # Both entries are packed representations of the native INT4 codes:
    # ``_weight_both`` holds two E2M1 planes (1 B/weight) and
    # ``_unit_weight_scales`` holds their block scales. The E4M3 FP8 operand is
    # an expansion (1 B/weight, one code per weight), so it is not a cache.
    _WEIGHT_CACHE_NAMES = ("_weight_both", "_unit_weight_scales")

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        if not hasattr(torch, "float4_e2m1fn_x2"):
            return False, RuntimeError("W4ANVFP4 requires native PyTorch FP4 support.")
        if not all(hasattr(torch.nn.functional, name) for name in ("scaled_mm", "ScalingType", "SwizzleType")):
            return False, RuntimeError("W4ANVFP4 requires PyTorch block-scaled FP4 GEMM support.")
        return True, None

    def __init__(self, *args, **kwargs):
        kwargs["backend"] = kwargs.pop("backend", BACKEND.GPTQ_W4A_NVFP4)
        super().__init__(*args, **kwargs)
        # The generic loader casts floating checkpoint buffers to its chosen
        # model dtype. Store the FP32 calibration scalar as exact INT32 bits.
        self.register_buffer("activation_global_scale_bits", torch.ones((), dtype=torch.float32).view(torch.int32))
        self.register_buffer("_weight_both", torch.empty(0, dtype=torch.float4_e2m1fn_x2), persistent=False)
        self.register_buffer("_unit_weight_scales", torch.empty(0, dtype=torch.float8_e4m3fn), persistent=False)

    @property
    def activation_global_scale(self) -> torch.Tensor:
        return self.activation_global_scale_bits.view(torch.float32)

    @torch.no_grad()
    def post_init(self):
        # Drop any previously staged operand caches first: if validation fails
        # below, forward() must see empty caches rather than operands decoded
        # from a layout that no longer matches the weights.
        self._invalidate_weight_cache()
        if not bool(torch.isfinite(self.activation_global_scale).all()) or not bool((self.activation_global_scale > 0).all()):
            raise ValueError("NVFP4 calibrated global scale must be positive and finite.")
        PackableQuantLinear.post_init(self)
        # NVFP4 skips W4AFP8Linear.post_init (it stages its own operand caches),
        # so the shared packed-layout checks must run here before the decode:
        # `_centered_int4_codes` is decode-only and assumes them proven.
        self._check_native_weight_layout()
        # The packed planes are stored transposed: contiguous rows are output
        # channels, each holding the K/2 bytes of one E2M1 plane.  Fill them in
        # bounded output-column tiles so the decode/encode intermediates never
        # scale with the whole layer.
        planes = torch.empty(
            (self.out_features * 2, self.in_features // 2),
            device=self.qweight.device,
            dtype=torch.uint8,
        )
        tile_columns = max(1, _NVFP4_WEIGHT_PACK_ELEMENTS // self.in_features)
        for start in range(0, self.out_features, tile_columns):
            stop = min(self.out_features, start + tile_columns)
            # Centered codes lie in [-8, 7] and both digits fit signed bytes.
            low = unpack_int4_codes(self.qweight[:, start:stop]).to(torch.int8).sub_(8)
            high = torch.div(low + 2, 4, rounding_mode="floor")
            # Reuse the private centered codes for the low base-4 digit.
            low.sub_(high, alpha=4)
            low_bytes = _pack_k(_fp4_balanced_codes(low)).view(torch.uint8)
            planes[start:stop].copy_(low_bytes.T)
            del low, low_bytes
            high_bytes = _pack_k(_fp4_balanced_codes(high)).view(torch.uint8)
            planes[self.out_features + start:self.out_features + stop].copy_(high_bytes.T)
            del high, high_bytes
        both_bytes = planes.T
        self._weight_both = both_bytes.view(torch.float4_e2m1fn_x2)
        unit = torch.ones(
            (self.out_features * 2, 8), device=self.qweight.device, dtype=torch.float8_e4m3fn
        )
        self._unit_weight_scales = _swizzle_scales(unit)
        # Mark readiness only after every packed cache is built. A mixed FP8
        # attention lane reuses the inherited per-forward operand staging,
        # which requires the same layout token contract as W4AFP8Linear.
        self._w4a_layout_token = self._weight_layout_token()
        self._w4a_weights_ready = True

    def _require_current_weights(self) -> None:
        """Reject changed native weights instead of revalidating them in place.

        ``W4AFP8Linear`` may revalidate a changed layout on the fly because it
        derives nothing from the weights: ``fp8_weight_operand()`` decodes the
        current ``qweight`` every call. This class also retains ``_weight_both``,
        a packed plane built from those codes in ``post_init()``. Letting the
        inherited refresh run would rewrite ``_w4a_layout_token`` to the *new*
        weights while the packed planes still encode the previous ones, so the
        freshness check in ``forward()`` would accept a stale cache. A changed
        native weight must therefore force a rebuild.
        """
        if not self._w4a_weights_ready:
            raise RuntimeError(
                "NVFP4 weights are not initialized; call post_init() after loading or packing."
            )
        if not self._weights_are_current():
            raise RuntimeError(
                "NVFP4 weights changed since post_init(); call post_init() again to rebuild the packed cache."
            )
        if not self._layout_token_is_observable():
            self._warn_unobservable_layout()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._weight_both.numel() == 0:
            raise RuntimeError("NVFP4 weight cache is absent; call post_init() after loading or packing.")
        self._require_current_weights()
        from .w4a_activation import W4AActivation, _CalibratedNVFP4Scale, pack_activation
        from .w4a_nvfp4_cuda import nvfp4_accumulate_group, nvfp4_pack_and_swizzle

        encoded = isinstance(x, W4AActivation)
        if not encoded and getattr(self, "_require_activation_stream", False):
            raise TypeError("This W4ANVFP4 Linear requires encoded FP4 input with block scales.")
        if encoded and x.mode == "w4afp8":
            return self._forward_fp8_operand(x)
        if encoded:
            if x.mode != "w4a_nvfp4" or x.shape[-1] != self.in_features or x.global_scale is None:
                raise ValueError("NVFP4 requires a matching scale-aware activation operand.")
            needs_rotation = bool(self.online_full_had or self.online_partial_had)
            if x.rotation_applied and not needs_rotation:
                raise ValueError("This NVFP4 operand was rotated for a different Linear contract.")
            if needs_rotation and not x.rotation_applied:
                rotated = self._apply_rotation_to_input(x.decode(torch.float32))
                x = pack_activation(
                    rotated, "w4a_nvfp4",
                    global_scale=(_CalibratedNVFP4Scale(self.activation_global_scale)
                                  if x.recipe in {"nvidia_headroom", "least_squares_headroom"}
                                  else None),
                    model_dtype=x.model_dtype, recipe=x.recipe
                )
            original_shape = x.shape[:-1] + (self.out_features,)
            rows = x.codes.shape[0]
            packed, activation_scales, global_scale = x.codes, x.scales, x.global_scale
            if (packed.device.type != "cuda" or packed.device != self._weight_both.device or
                    activation_scales.device != packed.device or global_scale.device != packed.device):
                raise ValueError("NVFP4 codes, scales, and prepared weights must share one CUDA device.")
            output_dtype = x.model_dtype
            device = packed.device
        else:
            if x.dtype not in (torch.float16, torch.bfloat16) or x.device.type != "cuda":
                raise ValueError("NVFP4 requires CUDA FP16 or BF16 input.")
            original_shape = x.shape[:-1] + (self.out_features,)
            rows = x.numel() // self.in_features
            output_dtype = x.dtype
            device = x.device
        if rows == 0:
            if encoded:
                return torch.empty(original_shape, device=device, dtype=x.model_dtype)
            return x.new_empty(original_shape)
        if not encoded:
            x = self._apply_rotation_to_input(x)
            x2 = x.contiguous().reshape(rows, self.in_features)
            global_scale = self.activation_global_scale
            recipe = getattr(self, "_w4a_activation_recipe", "least_squares")
            packed, activation_scales = nvfp4_pack_and_swizzle(x2, global_scale, recipe=recipe)
        accumulator = torch.empty((rows, self.out_features), device=device, dtype=torch.float32)
        output = torch.empty((rows, self.out_features), device=device, dtype=output_dtype)
        groups = self.in_features // 128
        for group in range(groups):
            start = group * 64
            a = packed[:, start:start + 64]
            a_scales = activation_scales[group]
            # Resolve optional FP4 APIs only on the native FP4 path. Importing
            # FP8 replay/stream support must not require these Torch features.
            both = F.scaled_mm(
                a, self._weight_both[start:start + 64], a_scales, F.ScalingType.BlockWise1x16,
                self._unit_weight_scales, F.ScalingType.BlockWise1x16,
                F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.float32,
            )
            nvfp4_accumulate_group(
                both, self.scales[group], global_scale,
                self.bias, accumulator, output,
                first=group == 0, last=group == groups - 1,
                token_scale=x.token_scale if encoded else None,
            )
        result = output.reshape(original_shape)
        return result


__all__ = ["W4ANVFP4Linear", "nvfp4_global_scale", "nvfp4_input"]
