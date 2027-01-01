# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-FileCopyrightText: 2026 the MACAQ authors
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# MACaQ MXFP4 inference kernels.
#
# Portions of this file are adapted from Huawei CSL's MACaQ reference
# implementation (https://github.com/huawei-csl/MACaQ, Apache License 2.0):
#   `quantize/macaq_mxfp4.py` (OCP MXFP4 packing / dequantization)
#   `vllm/macaq_weight_only.py` (W4A16 forward)
# Algorithm: "MACaQ: Fast, Model Agnostic Calibrated Quantization for
# Low-Precision Weights and Activations", Muller et al., arXiv:2611.10649.

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization import macaq as macaq_core
from ...utils import macaq_cuda
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.macaq_triton import (
    TRITON_AVAILABLE,
    mxfp4_w4a4_linear,
    mxfp4_w4a16_linear,
    triton_mxfp4_available,
)
from ...utils.torch import dynamo_is_compiling
from ..forward_dtype_lock import require_no_forward
from . import WeightOnlyQuantLinear
from ._adapter_output import finish_adapter
from ._checkpoint_layout import macaq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import cast_fp64_to_dtype, fp32_epilogue_context, linear_fp32_reduce
from ._pack_validation import validate_pack_tensor
from ._runtime_cache import tensor_cache_key


log = setup_logger()


# Extreme decoded MXFP4 magnitudes: every decoded weight is one of
# `E2M1_MAGNITUDES` times a power-of-two E8M0 scale.  Use the codebook's Python
# constants so this module also imports under `torch.device("meta")` (#5776).
_E2M1_MIN_NONZERO = macaq_core.E2M1_MIN_NONZERO_MAGNITUDE
_E2M1_MAX = macaq_core.E2M1_MAX_MAGNITUDE

# The activation dtypes the Torch fallback decodes a weight for. The answers
# are computed eagerly so a compiled graph reads them as Python constants
# (#5631), the same contract as the AWQ decode-range cache.
_DECODE_RANGE_DTYPES = (torch.float16, torch.bfloat16)

_MACAQ_SCALE_DTYPES = (
    (torch.uint8, torch.float8_e8m0fnu)
    if hasattr(torch, "float8_e8m0fnu")
    else (torch.uint8,)
)
_STANDARD_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

# Match Triton's compile/load error types by name so this module does not
# depend on Triton's exception layout or import path.
_TRITON_COMPILE_ERROR_NAMES = frozenset({
    "CompilationError",
    "OutOfResources",
    "PTXASError",
    "MissingTTIR",
})

# RuntimeError messages Triton emits when it cannot build or load a kernel for
# this device. Unrelated runtime failures (shape mismatches, invalid dtypes,
# kernel bugs) must propagate instead of latching the Torch fallback.
_TRITON_RUNTIME_FALLBACK_MARKERS = (
    "macaq: triton",
    "compilation failed",
    "compilation error",
    "could not create or locate cache dir",
    "could not find kernel function",
    "error encountered during parsing",
    "failed to compile",
    "failed to find c compiler",
    "failed to find c++ compiler",
    "failed to load newly compiled",
    "no kernel image is available",
    "out of resource",
    "ptxas",
    "triton only support cuda",
    "unable to resolve jitfunction",
)


def _triton_failure_is_transient(exc: BaseException) -> bool:
    """Whether a failed Triton launch may succeed on a later forward.

    A transient allocation failure must not poison the module for the rest of
    the process: the next forward can have enough free memory. Everything
    else (a compilation/resource limit or a pointer/device mismatch) is a
    property of this kernel on this device and stays latched.
    """

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc).lower()
    return "out of memory" in message or "outofmemory" in message


def _triton_failure_can_fall_back(exc: BaseException) -> bool:
    """Whether ``exc`` is a known Triton availability failure.

    Programming errors (``AssertionError``, ``TypeError``, ``AttributeError``,
    invalid shapes, ...) must reach the caller instead of silently latching
    the portable Torch path.
    """

    if _triton_failure_is_transient(exc):
        return True
    if any(cls.__name__ in _TRITON_COMPILE_ERROR_NAMES for cls in type(exc).__mro__):
        return True
    if not isinstance(exc, (RuntimeError, ValueError)):
        return False
    message = str(exc).lower()
    if "pointer argument cannot be accessed from triton" in message:
        return True
    return isinstance(exc, RuntimeError) and any(
        marker in message for marker in _TRITON_RUNTIME_FALLBACK_MARKERS
    )


class MacaqLinear(WeightOnlyQuantLinear):
    """Weight-only-safe MACaQ Linear with a portable Torch fallback.

    The packed weight stays in its MXFP4 representation between calls; the
    dense rotated-frame weight is reconstructed only for the current forward
    and released immediately.
    """

    # Packed E2M1 weights and E8M0 scales are always stored; the activation
    # transforms (`BH`, fitted `pre_scale`) are registered only for the
    # configured rotation/pre-scale mode, so an absent one is skipped.
    CHECKPOINT_REQUIRED_BUFFERS = ("W_packed", "W_scales", "BH", "pre_scale")

    # Measured on GB10 (sm_121), torch 2.11.0+cu130: every compile level passes,
    # but explicit capture fails because `dequantize_mxfp4` copies the CPU
    # `E2M1_MAGNITUDES` table to the device on each call.
    # The policy flag is about dynamo, not the eager capture: a static-cache
    # `generate()` traces this forward to one graph with zero breaks and the
    # compiled decode is up to 9x faster than the eager torch path (0.73 s vs
    # 6.67 s, #4984), so the auto-compile must stay on for `MACAQ_TORCH`.


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.COMPILE,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.CUDAGRAPH,
        backends=(BACKEND.MACAQ_TORCH,),
        methods=(METHOD.MACAQ,),
        formats={FORMAT.MXFP4_MACAQ: 100, FORMAT.MXFP4: 100},
        bits=(4,),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.ALL,),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32, torch.uint8),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "macaq"
    # The Hadamard block and the smoothing pre-scale are built in
    # `compute_dtype` and multiply the activations at the activation dtype.
    # The bias is not: it is added after the FP32 reduction, so a checkpoint
    # FP32 bias must survive a BF16 load instead of being rounded (#5632).
    MODEL_DTYPE_BUFFERS = ("BH", "pre_scale")
    CHECKPOINT_EXACT_DTYPE_BUFFERS = ("bias",)

    # Decode-range answers derived from the packed scales. The class defaults
    # keep a module usable before the first refresh; `clear_weight_cache()`
    # recomputes them on every load, move and state-dict copy (#5631).
    _packed_range_key = None
    _packed_range_fits = True
    _packed_range_fits_by_dtype = None

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return macaq_tensor_rules(module_config)

    def __init__(
        self,
        bits: int,
        group_size: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter: Adapter = None,
        register_buffers: bool = True,
        block_size: int = macaq_core.MXFP4_BLOCK,
        had_block: int = macaq_core.MXFP4_BLOCK,
        activation_precision: str = "w4a4",
        pre_mode: str = "balance",
        pre_alpha: float = 0.5,
        rotation: str = "hadamard",
        rounding: str = "reference",
        dtype: Optional[torch.dtype] = None,
        **kwargs,
    ):
        super().__init__(
            bits=int(bits),
            in_features=int(in_features),
            out_features=int(out_features),
            bias=bias,
            backend=kwargs.pop("backend", BACKEND.MACAQ_TORCH),
            adapter=adapter,
            register_buffers=False,
            pack_dtype=pack_dtype,
            dtype=dtype,
            **kwargs,
        )

        self.block_size = int(block_size)
        self.had_block = int(had_block)
        self.activation_precision = str(activation_precision).strip().lower()
        self.pre_mode = str(pre_mode).strip().lower()
        self.pre_alpha = float(pre_alpha)
        self.rotation = str(rotation).strip().lower()
        self.rounding = "reference" if rounding is None else str(rounding).strip().lower()
        if self.block_size != macaq_core.MXFP4_BLOCK:
            raise ValueError("MacaqLinear: OCP MXFP4 requires `block_size=32`.")
        if self.had_block < 32 or self.had_block & (self.had_block - 1):
            raise ValueError("MacaqLinear: `had_block` must be a power of two of at least 32.")
        if self.in_features % self.block_size or self.in_features % self.had_block:
            raise ValueError(
                f"MacaqLinear: in_features {self.in_features} must be divisible by "
                f"block_size={self.block_size} and had_block={self.had_block}."
            )
        if self.activation_precision not in ("w4a4", "w4a16"):
            raise ValueError("MacaqLinear: `activation_precision` must be `w4a4` or `w4a16`.")
        if self.rotation not in ("hadamard", "none"):
            raise ValueError("MacaqLinear: `rotation` must be `hadamard` or `none`.")
        if self.pre_mode not in ("balance", "none"):
            raise ValueError("MacaqLinear: `pre_mode` must be `balance` or `none`.")
        if self.rounding not in macaq_core.MACAQ_ROUNDING_MODES:
            raise ValueError("MacaqLinear: `rounding` must be `reference` or `rne`.")

        self.compute_dtype = (
            dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
        )
        self._triton_disabled = False
        # Identity BH for the fused W4A4 Triton kernel when `rotation="none"`;
        # built on first use, never saved.
        self._kernel_identity_bh = None

        # The quant config decides which activation transforms exist:
        # `rotation="hadamard"` stores `BH` and `pre_mode="balance"` stores
        # `pre_scale`. With neither, the layer is plain OCP MXFP4 (`W_packed`,
        # `W_scales`, optional `bias`) and the checkpoint format is `mxfp4`.
        # When present they are small and materialized eagerly so the module
        # has a real device to allocate packed storage on later (the looper
        # moves the module to the quantization device before calling `pack`).
        device = (
            next(iter(self._parameters.values())).device
            if self._parameters
            else torch.get_default_device()
        )
        if self.rotation == "hadamard":
            # `make_hadamard` returns a cached template. Copy it so pack/load
            # mutations on this module's buffer cannot change other modules.
            self.register_buffer(
                "BH",
                macaq_core.make_hadamard(
                    self.had_block, device=device, dtype=self.compute_dtype
                ).clone(),
            )
        else:
            self.BH = None
        if self.pre_mode == "balance":
            self.register_buffer(
                "pre_scale", torch.ones(self.in_features, dtype=self.compute_dtype, device=device)
            )
        else:
            self.pre_scale = None
        if bias:
            self.register_buffer(
                "bias", torch.zeros(self.out_features, dtype=self.compute_dtype, device=device)
            )
        else:
            self.bias = None

        if register_buffers:
            self._allocate_buffers(bias=bias)

    # ------------------------------------------------------------------
    # buffers
    # ------------------------------------------------------------------
    def _storage_device(self) -> torch.device:
        for buffer in self._buffers.values():
            if buffer is not None:
                return buffer.device
        return torch.get_default_device()

    def _allocate_buffers(self, *, bias: bool, device: Optional[torch.device] = None) -> None:
        """Allocate packed storage outside inference mode."""

        if device is None:
            device = self._storage_device()
        groups = self.in_features // self.block_size
        with torch.inference_mode(False):
            if "W_packed" not in self._buffers:
                self.register_buffer(
                    "W_packed",
                    torch.zeros((self.out_features, self.in_features // 2), dtype=torch.uint8, device=device),
                )
            if "W_scales" not in self._buffers:
                # Store E8M0 as raw bytes so every safetensors writer can
                # serialize the checkpoint; kernels view them as E8M0.
                self.register_buffer(
                    "W_scales",
                    torch.zeros((self.out_features, groups), dtype=torch.uint8, device=device),
                )
            if bias and self.bias is None:
                self.register_buffer(
                    "bias", torch.zeros(self.out_features, dtype=self.compute_dtype, device=device)
                )

    def _validate_state_values(
        self,
        *,
        w_packed: torch.Tensor,
        w_scales: torch.Tensor,
        pre_scale: Optional[torch.Tensor],
        bh: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
    ) -> None:
        if w_scales.dtype not in _MACAQ_SCALE_DTYPES:
            raise ValueError(
                f"MacaqLinear `{self.name}`: buffer `W_scales` must have dtype uint8 or "
                f"float8_e8m0fnu, got {w_scales.dtype}."
            )
        w_scales_bytes = w_scales if w_scales.dtype == torch.uint8 else w_scales.view(torch.uint8)
        # E8M0 0xFF is the format's NaN code, not a usable exponent: every
        # weight in the block decodes to NaN. The buffer holds raw uint8 bytes.
        if bool((w_scales_bytes == 255).any()):
            raise ValueError(
                f"MacaqLinear `{self.name}`: W_scales contains the reserved E8M0 NaN code 255."
            )
        if pre_scale is not None:
            if pre_scale.device.type != "meta" and not bool(
                (torch.isfinite(pre_scale) & (pre_scale > 0)).all()
            ):
                raise ValueError(
                    f"MacaqLinear `{self.name}`: pre_scale must be finite and positive."
                )
        if bh is not None and bh.device.type != "meta":
            if not bool(torch.isfinite(bh).all()):
                raise ValueError(f"MacaqLinear `{self.name}`: BH must be finite.")
            bh_fp32 = bh.to(torch.float32)
            gram = bh_fp32 @ bh_fp32.T
            eye = torch.eye(bh_fp32.shape[0], dtype=bh_fp32.dtype, device=bh_fp32.device)
            tolerance = 1e-3 * math.sqrt(bh_fp32.shape[0])
            if not bool(((gram - eye).abs().max() <= tolerance).item()):
                raise ValueError(
                    f"MacaqLinear `{self.name}`: BH must be orthogonal within "
                    f"tolerance {tolerance:.3g}."
                )
        if bias is not None and bias.device.type != "meta" and not bool(torch.isfinite(bias).all()):
            raise ValueError(f"MacaqLinear `{self.name}`: bias must be finite.")
        self._validate_decoded_range_tensors(w_packed, w_scales_bytes)

    def _validate_loaded_state(self) -> None:
        groups = self.in_features // self.block_size
        if tuple(self.W_packed.shape) != (self.out_features, self.in_features // 2):
            raise ValueError(
                f"MacaqLinear `{self.name}`: unexpected W_packed shape {tuple(self.W_packed.shape)}; "
                f"expected {(self.out_features, self.in_features // 2)}."
            )
        if tuple(self.W_scales.shape) != (self.out_features, groups):
            raise ValueError(
                f"MacaqLinear `{self.name}`: unexpected W_scales shape {tuple(self.W_scales.shape)}; "
                f"expected {(self.out_features, groups)}."
            )
        if self.pre_scale is not None and tuple(self.pre_scale.shape) != (self.in_features,):
            raise ValueError(f"MacaqLinear `{self.name}`: unexpected pre_scale shape.")
        if self.BH is not None and tuple(self.BH.shape) != (self.had_block, self.had_block):
            raise ValueError(f"MacaqLinear `{self.name}`: unexpected BH shape.")
        self._validate_state_values(
            w_packed=self.W_packed,
            w_scales=self.W_scales,
            pre_scale=self.pre_scale,
            bh=self.BH,
            bias=self.bias,
        )

    def _validate_decoded_range_tensors(
        self, w_packed: torch.Tensor, w_scales: torch.Tensor
    ) -> None:
        """Reject packed codes whose FP32 decode overflows to inf or NaN."""

        if (
            w_packed.device.type == "meta"
            or w_scales.device.type == "meta"
            or w_packed.numel() == 0
            or w_scales.numel() == 0
        ):
            return
        groups = self.in_features // self.block_size
        scales = macaq_core.decode_mxfp4_scales(
            w_scales, self.out_features, groups
        )
        magnitudes = torch.tensor(
            macaq_core.E2M1_MAGNITUDE_VALUES,
            dtype=torch.float32,
            device=scales.device,
        )
        bytes_per_group = self.block_size // 2
        row_bytes = self.in_features // 2
        rows_per_chunk = max(1, (8 << 20) // max(1, row_bytes))
        packed = w_packed[: self.out_features, :row_bytes]
        for start in range(0, self.out_features, rows_per_chunk):
            stop = min(self.out_features, start + rows_per_chunk)
            chunk = packed[start:stop]
            if chunk.device != scales.device:
                chunk = chunk.to(device=scales.device)
            magnitude_code = torch.maximum(chunk & 0x07, (chunk >> 4) & 0x07)
            per_group = magnitude_code.reshape(
                stop - start, groups, bytes_per_group
            ).amax(dim=-1)
            decoded_bound = magnitudes[per_group.to(torch.long)] * scales[start:stop]
            if not bool(torch.isfinite(decoded_bound).all()):
                raise ValueError(
                    f"MacaqLinear `{self.name}`: packed weights decode to "
                    "non-finite values."
                )

    def _validate_decoded_range(self) -> None:
        """Reject packed codes whose FP32 decode overflows to inf or NaN."""

        self._validate_decoded_range_tensors(self.W_packed, self.W_scales)

    def post_init(self):
        self._validate_loaded_state()
        self._refresh_packed_range_fits()
        super().post_init()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        bias = state_dict.get(prefix + "bias") if state_dict is not None else None
        if (
            self.bias is not None
            and isinstance(bias, torch.Tensor)
            and bias.shape == self.bias.shape
            and bias.dtype != self.bias.dtype
        ):
            require_no_forward(self, "change checkpoint bias dtype")
            assign = isinstance(local_metadata, dict) and bool(
                local_metadata.get("assign_to_params_buffers", False)
            )
            if not assign:
                # Copy loading uses the destination dtype. Allocate the
                # checkpoint width before the base class copies the values.
                with torch.inference_mode(False):
                    self.bias = torch.empty_like(self.bias, dtype=bias.dtype)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    @property
    def plain_mxfp4(self) -> bool:
        """Whether the layer is plain OCP MXFP4 with no activation transform.

        True for ``rotation="none"`` with ``pre_mode="none"``, which trades
        accuracy for faster inference: the W4A16 forward is a plain MXFP4
        dequantize-matmul.
        """

        return self.BH is None and self.pre_scale is None

    # ------------------------------------------------------------------
    # packing
    # ------------------------------------------------------------------
    def pack(self, linear: nn.Module = None, *, macaq_result=None, **kwargs):
        """Fill the packed buffers from a :class:`MacaqQuantResult`."""

        del kwargs
        if macaq_result is None:
            raise ValueError(
                "MacaqLinear.pack requires a `macaq_result` produced by the MACaQ quantizer."
            )
        bias = None if linear is None else getattr(linear, "bias", None)
        if linear is not None and (bias is not None) != (self.bias is not None):
            raise ValueError(
                f"MacaqLinear `{self.name}`: source bias does not match the target module "
                f"(source has bias={bias is not None}, target has bias={self.bias is not None})."
            )
        self.load_quant_result(macaq_result, bias=bias)

    @torch.no_grad()
    def load_quant_result(self, result, bias: Optional[torch.Tensor] = None) -> None:
        require_no_forward(self, "load a MACaQ quantization result")
        context = f"MacaqLinear `{self.name}`"
        if bias is not None and self.bias is None:
            raise ValueError(
                f"{context}: received a bias for a module built without one."
            )
        if bias is None and self.bias is not None:
            raise ValueError(
                f"{context}: buffer `bias` is required for a module built with bias=True."
            )
        for field, expected in (
            ("in_features", self.in_features),
            ("out_features", self.out_features),
            ("block_size", self.block_size),
        ):
            if hasattr(result, field):
                actual = getattr(result, field)
                if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
                    raise ValueError(
                        f"{context}: `{field}` must be {expected}, got {actual!r}."
                    )

        groups = self.in_features // self.block_size
        w_packed = validate_pack_tensor(
            getattr(result, "W_packed", None),
            context=context,
            field="W_packed",
            shape=(self.out_features, self.in_features // 2),
            dtype=torch.uint8,
        )
        w_scales = validate_pack_tensor(
            getattr(result, "W_scales", None),
            context=context,
            field="W_scales",
            shape=(self.out_features, groups),
            dtype=None,
        )
        if w_scales.dtype not in _MACAQ_SCALE_DTYPES:
            raise ValueError(
                f"{context}: buffer `W_scales` must have dtype uint8 or float8_e8m0fnu, "
                f"got {w_scales.dtype}."
            )
        w_scales_bytes = w_scales if w_scales.dtype == torch.uint8 else w_scales.view(torch.uint8)

        bh = validate_pack_tensor(
            getattr(result, "BH", None),
            context=context,
            field="BH",
            shape=(self.had_block, self.had_block),
            dtype=None,
        )
        if bh.dtype not in _STANDARD_FLOAT_DTYPES:
            raise ValueError(
                f"{context}: buffer `BH` must be standard floating-point, got {bh.dtype}."
            )
        if self.BH is None:
            eye = torch.eye(self.had_block, dtype=bh.dtype, device=bh.device)
            if not torch.equal(bh, eye):
                raise ValueError(
                    f"MacaqLinear `{self.name}`: `rotation=\"none\"` layer received a rotated result."
                )
            bh_prepared: Optional[torch.Tensor] = None
        else:
            bh_prepared = bh.detach().to(dtype=self.BH.dtype)

        result_pre_scale = getattr(result, "pre_scale", None)
        if self.pre_scale is None:
            if result_pre_scale is not None:
                raise ValueError(
                    f"MacaqLinear `{self.name}`: `pre_mode=\"none\"` layer received a D1 pre-scale."
                )
            pre_scale_prepared: Optional[torch.Tensor] = None
        elif result_pre_scale is not None:
            validate_pack_tensor(
                result_pre_scale,
                context=context,
                field="pre_scale",
                shape=(self.in_features,),
                dtype=None,
            )
            if result_pre_scale.dtype not in _STANDARD_FLOAT_DTYPES:
                raise ValueError(
                    f"{context}: buffer `pre_scale` must be standard floating-point, "
                    f"got {result_pre_scale.dtype}."
                )
            pre_scale_prepared = result_pre_scale.detach().to(dtype=self.pre_scale.dtype)
        else:
            pre_scale_prepared = None

        if bias is not None:
            validate_pack_tensor(
                bias,
                context=context,
                field="bias",
                shape=(self.out_features,),
                dtype=None,
            )
            if bias.dtype not in _STANDARD_FLOAT_DTYPES:
                raise ValueError(
                    f"{context}: buffer `bias` must be standard floating-point, got {bias.dtype}."
                )

        self._validate_state_values(
            w_packed=w_packed,
            w_scales=w_scales_bytes,
            pre_scale=pre_scale_prepared,
            bh=bh_prepared,
            bias=bias,
        )

        if "W_packed" not in self._buffers:
            alloc_device = (
                None if any(b is not None for b in self._buffers.values()) else w_packed.device
            )
            self._allocate_buffers(bias=self.bias is not None, device=alloc_device)
        device = self.W_packed.device
        self.W_packed.data.copy_(w_packed.detach().to(device=device, dtype=torch.uint8))
        self.W_scales.data.copy_(w_scales_bytes.detach().to(device=device))
        if self.pre_scale is not None:
            if pre_scale_prepared is not None:
                self.pre_scale.data.copy_(pre_scale_prepared.to(device=device))
            else:
                # Zero-sample fallback modules skip D1 inside a D1 layout.
                self.pre_scale.data.fill_(1.0)
        if self.BH is not None:
            self.BH.data.copy_(bh_prepared.to(device=device))
        if bias is not None:
            # Keep the source dtype: an FP32 bias such as -257 is -256 in
            # BF16, and the rounded value no longer cancels the product
            # (#5632). `linear_fp32_reduce` adds a wider bias in FP32 and
            # rounds only the final output. A dtype change replaces the
            # buffer outside inference mode, like `_allocate_buffers`.
            stored = bias.detach().to(device=device)
            if stored.dtype == self.bias.dtype:
                self.bias.data.copy_(stored)
            else:
                with torch.inference_mode(False):
                    self.bias = stored.clone()
        # The packed storage is final for this checkpoint; decide once whether
        # a half activation dtype can hold it (#5631).
        self._refresh_packed_range_fits()

    # ------------------------------------------------------------------
    # packed decode range
    # ------------------------------------------------------------------
    def _compute_packed_range_fits(self, dtype: torch.dtype) -> bool:
        """Whether every decoded MXFP4 weight is finite and nonzero in ``dtype``.

        The checkpoint stores one E8M0 scale per 32-value block, so a decoded
        weight is at most ``6 * scale`` and its smallest nonzero magnitude is
        ``0.5 * scale``. Above the dtype's largest finite value the decode
        yields ``inf``; below its smallest subnormal it yields ``0``. Either
        corruption happens inside the decode, before the FP32 reduction can
        help, so the caller must decode wide instead (#5631). The bound is
        conservative: it reads the scales, not the packed codes, so a block
        whose codes stay small may pick the wide decode for nothing.
        """

        if dtype not in _DECODE_RANGE_DTYPES:
            return True
        scales = getattr(self, "W_scales", None)
        if scales is None or scales.numel() == 0 or scales.device.type == "meta":
            return True
        scale = macaq_core.decode_mxfp4_scales(
            scales, self.out_features, self.in_features // self.block_size
        ).abs()
        converted = scale.to(dtype)
        representable = (
            converted.isfinite()
            & (converted * _E2M1_MAX).isfinite()
            & ~((scale > 0) & ((converted * _E2M1_MIN_NONZERO) == 0))
        )
        # An E8M0 0xFF block decodes to NaN in every dtype; widening cannot
        # recover it, so it must not select the wide path.
        return bool((representable | torch.isnan(scale)).all())

    def _refresh_packed_range_fits(self) -> None:
        """Precompute the per-dtype answers a compiled forward reads.

        A host reduction is neither traceable nor legal during CUDA-graph
        capture, so the compiled path reads a plain Python constant (dynamo
        guards on it, and a change recompiles). This runs wherever the packed
        storage can change: ``post_init()``, ``load_quant_result()``, and a
        device/dtype move or state-dict load (both via ``_apply`` ->
        ``clear_weight_cache()``).
        """

        self._packed_range_key = None
        self._packed_range_fits_by_dtype = {
            dtype: self._compute_packed_range_fits(dtype) for dtype in _DECODE_RANGE_DTYPES
        }

    def clear_weight_cache(self) -> None:
        """Drop the derived decode-range answers after a load, move or mutation."""

        self._packed_range_key = None
        self._packed_range_fits = True
        if hasattr(self, "W_scales"):
            self._refresh_packed_range_fits()

    def _packed_range_fits_dtype(self, dtype: torch.dtype) -> bool:
        """Whether the packed weight decodes into ``dtype`` without range loss."""

        if dtype not in _DECODE_RANGE_DTYPES:
            return True
        scales = getattr(self, "W_scales", None)
        if scales is None or scales.device.type == "meta":
            return True
        if not dynamo_is_compiling():
            key = (tensor_cache_key(scales), dtype)
            if key == self._packed_range_key:
                return self._packed_range_fits
            if scales.device.type != "cuda" or not torch.cuda.is_current_stream_capturing():
                fits = self._compute_packed_range_fits(dtype)
                self._packed_range_key = key
                self._packed_range_fits = fits
                # Refresh the compiled-region answer after eager scale edits.
                if self._packed_range_fits_by_dtype is not None:
                    self._packed_range_fits_by_dtype[dtype] = fits
                return fits
        precomputed = self._packed_range_fits_by_dtype
        # A caller who skipped preparation still gets a range-safe decode.
        return precomputed is not None and precomputed[dtype]

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def dequantize(self, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode the packed MXFP4 weight in the rotated frame (current call only)."""

        dtype = self.compute_dtype if dtype is None else dtype
        if (not dynamo_is_compiling() and self.W_packed.shape[1] * 2 == self.in_features
                and macaq_cuda.supported(self.W_packed.device, dtype)):
            return macaq_cuda.decode(self.W_packed, self.W_scales, dtype)
        return macaq_core.dequantize_mxfp4(
            self.W_packed,
            self.W_scales,
            self.in_features,
            dtype=dtype,
        )

    @torch.no_grad()
    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode the packed weight into the model's original frame.

        The checkpoint stores the rotated, pre-scaled frame.  Decode and fold
        that transform in FP64, then narrow once to the requested dtype so a
        large finite weight cannot overflow an intermediate FP32 value.
        """

        target_dtype = torch.float32 if dtype is None else dtype
        weight = torch.empty(
            (self.out_features, self.in_features),
            dtype=target_dtype,
            device=self.W_packed.device,
        )
        if self.out_features == 0:
            return weight
        # Metal and other portable backends can export through CPU FP64 tiles.
        device = self.W_packed.device
        compute_device = device if device.type in ("cpu", "cuda") else torch.device("cpu")
        bh = self.BH.to(compute_device) if self.BH is not None else None
        pre_scale = self.pre_scale.to(compute_device) if self.pre_scale is not None else None
        tile_rows = max(1, (1024 * 1024) // max(1, self.in_features))
        for start in range(0, self.out_features, tile_rows):
            stop = min(self.out_features, start + tile_rows)
            decoded = macaq_core.dequantize_mxfp4(
                self.W_packed[start:stop].to(compute_device),
                self.W_scales[start:stop].to(compute_device),
                self.in_features,
                dtype=torch.float64,
            )
            restored = macaq_core.restore_weight_frame(
                decoded, bh, pre_scale, dtype=torch.float64
            )
            weight[start:stop].copy_(cast_fp64_to_dtype(restored, target_dtype))
        return weight

    def _forward_dtype(self, x: torch.Tensor) -> torch.dtype:
        """Follow the activation dtype so a later ``.to()`` cannot go stale.

        ``compute_dtype`` is fixed when the module is built, while ``.to()``
        moves ``BH``/``pre_scale``/``bias`` to a new dtype.  Deriving the
        forward dtype from the input keeps both the Torch fallback and the
        Triton kernels' operands consistent and returns the activation dtype,
        even when the module was moved after ``__init__``.
        """

        if x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return x.dtype
        return self.compute_dtype

    def _forward_torch(self, x_flat: torch.Tensor) -> torch.Tensor:
        dtype = self._forward_dtype(x_flat)
        # A finite MXFP4 weight that the activation dtype cannot hold decodes
        # to `inf`, and its zero lanes then turn the dot into `0 * inf = NaN`
        # (#5631). Keep the decode and the reduction in FP32 there and round
        # only the final output (`forward` rounds to `x.dtype`); the narrow
        # path stays untouched when the packed range fits.
        wide = not self._packed_range_fits_dtype(dtype)
        weight = self.dequantize(dtype=torch.float32 if wide else dtype)
        pre_scale, bh = self.pre_scale, self.BH
        if self.activation_precision == "w4a4":
            xb = macaq_core.macaq_quantize_activations(
                x_flat, pre_scale, bh, self.block_size, rounding=self.rounding
            ).to(dtype)
        else:
            xb = x_flat.to(dtype)
            if pre_scale is not None:
                xb = xb * pre_scale.to(dtype)
            if bh is not None:
                xb = macaq_core.rotate_blocks(xb, bh)
        if wide:
            # The activation transform above stays at the activation dtype;
            # only the dot's operands widen. Ambient autocast would narrow the
            # FP32 decode back to the activation dtype (turning a finite value
            # into `inf`), so keep the consuming reduction out of it (#5771).
            xb = xb.to(torch.float32)
            with fp32_epilogue_context(xb.device.type):
                return linear_fp32_reduce(xb, weight, self.bias)
        # Pass the stored bias unchanged; `linear_fp32_reduce` keeps a wider
        # bias out of the low-precision operands and adds it in FP32 (#5632).
        return linear_fp32_reduce(xb, weight, self.bias)

    def _forward_triton(self, x_flat: torch.Tensor) -> torch.Tensor:
        # Like `_forward_torch`, the Triton path must not trust the build-time
        # `compute_dtype`: `.to(dtype)` moves the buffers but not the attribute.
        dtype = self._forward_dtype(x_flat)
        if self.activation_precision == "w4a4":
            # Large CUDA prefills can apply D1 directly without an identity rotation.
            bh = self.BH
            if bh is None and self.pre_scale is not None and not macaq_cuda.use_direct_packer(x_flat, self.pre_scale):
                bh = self._kernel_identity_bh
                if bh is None or bh.device != x_flat.device or bh.dtype != dtype:
                    bh = torch.eye(self.had_block, dtype=dtype, device=x_flat.device)
                    self._kernel_identity_bh = bh
            return mxfp4_w4a4_linear(
                x_flat,
                self.W_packed,
                self.W_scales,
                pre_scale=self.pre_scale,
                bh=bh,
                bias=self.bias,
                rounding=self.rounding,
            )
        return mxfp4_w4a16_linear(
            x_flat,
            self.W_packed,
            self.W_scales,
            pre_scale=self.pre_scale,
            bh=self.BH,
            bias=self.bias,
            compute_dtype=dtype,
            wide_weight=not self._packed_range_fits_dtype(dtype),
        )

    def _can_use_triton(self, x: torch.Tensor) -> bool:
        return (
            not self._triton_disabled
            and self.backend == BACKEND.MACAQ_TRITON
            and TRITON_AVAILABLE
            and x.is_cuda
            and triton_mxfp4_available(x.device)
        )

    def forward(self, x: torch.Tensor):
        original_shape = x.shape[:-1] + (self.out_features,)
        x_flat = x.reshape(-1, x.shape[-1])

        if x_flat.shape[0] == 0:
            return self.empty_linear_output(x_flat).reshape(original_shape)
        if self._can_use_triton(x_flat):
            try:
                output = self._forward_triton(x_flat)
            except Exception as exc:
                if not _triton_failure_can_fall_back(exc):
                    raise
                if not _triton_failure_is_transient(exc):
                    self._triton_disabled = True
                log.warn.once(
                    f"MACaQ Triton kernel unavailable on {x_flat.device} "
                    f"({type(exc).__name__}: {exc}); using the portable Torch path."
                )
                output = self._forward_torch(x_flat)
        else:
            output = self._forward_torch(x_flat)

        output = output.to(x.dtype)
        return finish_adapter(x_flat, output, self.adapter).reshape(original_shape)


class MacaqTritonLinear(MacaqLinear):
    """NVIDIA CUDA and RDNA4 gfx1201 Triton MXFP4 Linear."""

    # Measured on GB10 (sm_121), torch 2.11.0+cu130: eager runs and an explicit
    # torch.cuda.graph capture succeeds, but dynamo breaks on
    # `torch.cuda.device_count()` (non-Tensor return): EAGER only.
    # The torch path's #4984 opt-in covers `MacaqLinear`'s straight-line
    # MXFP4 dequant; this Triton decode breaks the dynamo graph on
    # `torch.cuda.device_count()`, so it must not inherit the opt-in.

    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.EAGER,
        backends=(BACKEND.MACAQ_TRITON,),
        methods=(METHOD.MACAQ,),
        formats={FORMAT.MXFP4_MACAQ: 100, FORMAT.MXFP4: 100},
        bits=(4,),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(1,),
        pack_dtypes=(torch.int32, torch.uint8),
        adapters=(Lora,),
        devices=(DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )

    @classmethod
    def validate_once(cls):
        if not TRITON_AVAILABLE:
            return False, RuntimeError("MacaqTritonLinear requires Triton.")
        if not torch.cuda.is_available():
            return False, RuntimeError("MacaqTritonLinear requires an accelerator device.")
        return True, None

    @classmethod
    def validate_device(cls, device):
        super().validate_device(device)
        if not triton_mxfp4_available(device):
            raise NotImplementedError(
                "MacaqTritonLinear requires NVIDIA CUDA or ROCm RDNA4 gfx1201 "
                "with Triton; use BACKEND.MACAQ_TORCH otherwise."
            )

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("backend", BACKEND.MACAQ_TRITON)
        super().__init__(*args, **kwargs)
        self.backend = BACKEND.MACAQ_TRITON


__all__ = ["MacaqLinear", "MacaqTritonLinear"]
