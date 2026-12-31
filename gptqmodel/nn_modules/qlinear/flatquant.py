# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FlatQuant linear layer for the ``flatquant-v1`` packed layout.

The projection stores quantized codes for the transformed weight
``W @ (D P)^{-T}`` with ``P = P1 ⊗ P2`` and online FP16 factors for the
input transform ``x -> (x * D) @ P``. The forward applies the transform in
FP32, optionally quantizes the activation per token, decodes weight rows in
bounded tiles, reduces in FP32, adds the FP32 bias once, and casts back to
the activation dtype. No dense decoded weight is retained.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.flatquant import (
    _quantize_activation_rows_inplace,
    _stored_factor_inverse,
    factor_dims,
    kron_right,
)
from ...quantization.flatquant_codec import (
    SUPPORTED_ACT_BITS,
    SUPPORTED_BITS,
    decode_weight,
    group_count,
    packed_bytes,
    validate_act_bits,
    validate_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import flatquant_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


class FlatQuantLinear(WeightOnlyQuantLinear):
    """Portable Torch FlatQuant projection with learnable Kronecker transform."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "fq_codes",
        "fq_scales",
        "fq_left",
        "fq_right",
        "fq_diag",
        "fq_act_clip",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "fq_codes",
        "fq_scales",
        "fq_left",
        "fq_right",
        "fq_diag",
        "fq_act_clip",
    )


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.FLATQUANT_TORCH,),
        methods=(METHOD.FLATQUANT,),
        formats={FORMAT.FLATQUANT: 100},
        bits=tuple(SUPPORTED_BITS),
        desc_act=(False,),
        sym=(True,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="FlatQuant applies its Kronecker transform and decodes weight tiles inside forward.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "flatquant"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    MODEL_DTYPE_BUFFERS = ()

    DECODE_TILE_VALUES = 1 << 20
    ACTIVATION_TILE_VALUES = 1 << 20

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return flatquant_tensor_rules(module_config)

    @classmethod
    def validate(
        cls,
        bits: int,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = True,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
        pack_dtype: Optional[torch.dtype] = None,
        dtype: Optional[torch.dtype] = None,
        dynamic: Optional[dict] = None,
        device=None,
        trainable: Optional[bool] = None,
        adapter=None,
        a_bits: int = 4,
    ):
        ok_once, exp_once = cls.cached_validate_once()
        if not ok_once:
            return False, exp_once
        return cls._validate(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            pack_dtype=pack_dtype,
            dtype=dtype,
            dynamic=dynamic,
            in_features=in_features,
            out_features=out_features,
            device=device,
            trainable=trainable,
            adapter=adapter,
            a_bits=a_bits,
        )

    @classmethod
    def _validate(
        cls,
        bits: int = 4,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = True,
        pack_dtype: Optional[torch.dtype] = None,
        dtype: Optional[torch.dtype] = None,
        dynamic: Optional[dict] = None,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
        device=None,
        trainable: Optional[bool] = None,
        adapter=None,
        check_platform: bool = True,
        a_bits: int = 4,
    ):
        ok, err = super()._validate(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            pack_dtype=pack_dtype,
            dtype=dtype,
            dynamic=dynamic,
            in_features=in_features,
            out_features=out_features,
            device=device,
            trainable=trainable,
            adapter=adapter,
            check_platform=check_platform,
        )
        if not ok:
            return ok, err
        if desc_act not in (False, None):
            return False, NotImplementedError(
                f"{cls} only supports desc_act `[False]`: actual desc_act = `{desc_act}`"
            )
        if isinstance(bits, bool) or bits not in SUPPORTED_BITS:
            return False, NotImplementedError(
                f"{cls} only supports bits `{list(SUPPORTED_BITS)}`: actual bits = `{bits}`"
            )
        if isinstance(a_bits, bool) or a_bits not in SUPPORTED_ACT_BITS:
            return False, NotImplementedError(
                f"{cls} only supports activation bits `{list(SUPPORTED_ACT_BITS)}`: actual a_bits = `{a_bits}`"
            )
        if sym not in (True,):
            return False, NotImplementedError(
                f"{cls} only supports symmetric `[True]` quantization: actual sym = `{sym}`"
            )
        if isinstance(group_size, bool) or not isinstance(group_size, int):
            return False, NotImplementedError(
                f"{cls} only supports `-1` or a positive group_size: actual group_size = `{group_size}`"
            )
        if group_size == 0 or group_size < -1:
            return False, NotImplementedError(
                f"{cls} only supports `-1` or a positive group_size: actual group_size = `{group_size}`"
            )
        return True, None

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = True,
        a_bits: int = 4,
        format: FORMAT = FORMAT.FLATQUANT,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.FLATQUANT_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
        **kwargs,
    ):
        del lm_head_name
        requested_group_size = -1 if group_size is None else int(group_size)
        super().__init__(
            bits=bits,
            in_features=int(in_features),
            out_features=int(out_features),
            bias=bias,
            backend=backend,
            adapter=adapter,
            name=name,
            register_buffers=False,
            pack_dtype=pack_dtype,
            dtype=dtype,
            bias_dtype=bias_dtype,
            **kwargs,
        )
        _, err = self.validate(
            bits=bits,
            group_size=requested_group_size,
            desc_act=desc_act,
            sym=sym,
            in_features=int(in_features),
            out_features=int(out_features),
            pack_dtype=pack_dtype,
            dtype=dtype,
            adapter=adapter,
            a_bits=a_bits,
        )
        if err is not None:
            raise err
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = requested_group_size
        self.group_size = self.in_features if self.requested_group_size <= 0 else self.requested_group_size
        self.desc_act = bool(desc_act)
        self.sym = bool(sym)
        self.a_bits = validate_act_bits(a_bits)
        self.left_size, self.right_size = factor_dims(self.in_features)
        self._has_bias = bool(bias)
        self._packed_validated = False
        if register_buffers:
            self._allocate_buffers(bias=bias)
        elif not bias:
            self.bias = None

    def _allocate_buffers(self, *, bias: bool) -> None:
        rows, columns = self.out_features, self.in_features
        device = getattr(self, "device", None)
        if not isinstance(device, (torch.device, str)):
            device = torch.get_default_device()
        groups = group_count(columns, self.requested_group_size)
        with torch.inference_mode(False):
            self.register_buffer(
                "fq_codes",
                torch.zeros(
                    (rows, packed_bytes(columns, self.bits)),
                    dtype=torch.uint8,
                    device=device,
                ),
            )
            self.register_buffer(
                "fq_scales",
                torch.ones((rows, groups), dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "fq_left",
                torch.eye(self.left_size, dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "fq_right",
                torch.eye(self.right_size, dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "fq_diag",
                torch.ones(columns, dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "fq_act_clip",
                torch.ones(2, dtype=torch.float16, device=device),
            )
            if bias:
                self.__dict__.pop("bias", None)
                self.register_buffer("bias", torch.zeros(rows, dtype=torch.float32, device=device))
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """FlatQuant retains only packed codes, scales and transform buffers."""

    def pack(self, linear: nn.Module = None, *, flatquant_result=None, **kwargs):
        """Copy a ``FlatQuantQuantResult`` payload into the persistent buffers."""

        del kwargs
        if flatquant_result is None:
            raise ValueError("FlatQuantLinear.pack requires a `flatquant_result`.")
        result = flatquant_result
        if int(result.bits) != int(self.bits):
            raise ValueError(
                f"FlatQuantLinear `{self.name}`: built for {self.bits}-bit codes but the result is {result.bits}-bit."
            )
        if int(result.a_bits) != int(self.a_bits):
            raise ValueError(
                f"FlatQuantLinear `{self.name}`: built for {self.a_bits}-bit activations "
                f"but the result is {result.a_bits}-bit."
            )
        if int(result.in_features) != self.in_features or int(result.out_features) != self.out_features:
            raise ValueError(f"FlatQuantLinear `{self.name}`: dimensions do not match the result.")
        if int(result.group_size) != self.requested_group_size:
            raise ValueError(
                f"FlatQuantLinear `{self.name}`: group_size {self.requested_group_size} != result {result.group_size}."
            )
        validate_tensors(
            result.codes,
            result.scales,
            in_features=self.in_features,
            out_features=self.out_features,
            group_size=self.requested_group_size,
            bits=self.bits,
        )
        if tuple(result.left.shape) != (self.left_size, self.left_size):
            raise ValueError(
                f"FlatQuantLinear `{self.name}`: left factor must have shape "
                f"{(self.left_size, self.left_size)}, got {tuple(result.left.shape)}."
            )
        if tuple(result.right.shape) != (self.right_size, self.right_size):
            raise ValueError(
                f"FlatQuantLinear `{self.name}`: right factor must have shape "
                f"{(self.right_size, self.right_size)}, got {tuple(result.right.shape)}."
            )
        if tuple(result.diag.shape) != (self.in_features,):
            raise ValueError(f"FlatQuantLinear `{self.name}`: diag must have {self.in_features} entries.")
        if tuple(result.act_clip.shape) != (2,):
            raise ValueError(f"FlatQuantLinear `{self.name}`: activation clip factors must have shape (2,).")
        for name, tensor in (
            ("left", result.left),
            ("right", result.right),
            ("diag", result.diag),
            ("act_clip", result.act_clip),
        ):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"FlatQuantLinear `{self.name}`: {name} must be finite.")
        if bool((result.diag <= 0).any()):
            raise ValueError(f"FlatQuantLinear `{self.name}`: diag must be positive.")
        if bool((result.act_clip < 0).any()) or bool((result.act_clip > 1).any()):
            raise ValueError(f"FlatQuantLinear `{self.name}`: act_clip must lie in [0, 1].")
        left_fp16 = result.left.to(dtype=torch.float16)
        right_fp16 = result.right.to(dtype=torch.float16)
        diag_fp16 = result.diag.to(dtype=torch.float16)
        clip_fp16 = result.act_clip.to(dtype=torch.float16)
        for name, tensor in (
            ("left", left_fp16),
            ("right", right_fp16),
            ("diag", diag_fp16),
            ("act_clip", clip_fp16),
        ):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"FlatQuantLinear `{self.name}`: {name} is not representable in float16.")
        if bool((diag_fp16 <= 0).any()):
            raise ValueError(f"FlatQuantLinear `{self.name}`: diag is not positive in float16.")
        _stored_factor_inverse(left_fp16, "left", self.name)
        _stored_factor_inverse(right_fp16, "right", self.name)
        stored_bias = result.bias
        if (stored_bias is not None) != self._has_bias:
            raise ValueError(f"FlatQuantLinear `{self.name}`: bias presence does not match the packed result.")
        if stored_bias is not None:
            if tuple(stored_bias.shape) != (self.out_features,):
                raise ValueError(f"FlatQuantLinear `{self.name}`: bias must have {self.out_features} entries.")
            stored_bias = stored_bias.to(dtype=torch.float32)
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError(f"FlatQuantLinear `{self.name}`: bias must be finite.")
        if not hasattr(self, "fq_codes"):
            self._allocate_buffers(bias=self._has_bias)
        device = self.fq_codes.device
        self.fq_codes.data.copy_(result.codes.to(device=device))
        self.fq_scales.data.copy_(result.scales.to(device=device))
        self.fq_left.data.copy_(left_fp16.to(device=device))
        self.fq_right.data.copy_(right_fp16.to(device=device))
        self.fq_diag.data.copy_(diag_fp16.to(device=device))
        self.fq_act_clip.data.copy_(clip_fp16.to(device=device))
        if stored_bias is not None:
            self.bias.data.copy_(stored_bias.to(device=device))
        self._packed_validated = False
        self.clear_weight_cache()

    def _load_from_state_dict(self, *args, **kwargs):
        self._packed_validated = False
        super()._load_from_state_dict(*args, **kwargs)

    def _validate_loaded_state(self) -> None:
        self._packed_validated = False
        if self.checkpoint_payload_is_meta():
            return
        validate_tensors(
            self.fq_codes,
            self.fq_scales,
            in_features=self.in_features,
            out_features=self.out_features,
            group_size=self.requested_group_size,
            bits=self.bits,
        )
        expected = {
            "fq_left": ((self.left_size, self.left_size), torch.float16),
            "fq_right": ((self.right_size, self.right_size), torch.float16),
            "fq_diag": ((self.in_features,), torch.float16),
            "fq_act_clip": ((2,), torch.float16),
        }
        for name, (shape, dtype) in expected.items():
            tensor = getattr(self, name)
            if tuple(tensor.shape) != shape or tensor.dtype != dtype:
                raise ValueError(
                    f"FlatQuantLinear `{self.name}`: `{name}` must have "
                    f"shape {shape} and dtype {dtype}, got {tuple(tensor.shape)} and {tensor.dtype}."
                )
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"FlatQuantLinear {self.name}: `{name}` must be finite.")
        _stored_factor_inverse(self.fq_left, "left", self.name)
        _stored_factor_inverse(self.fq_right, "right", self.name)
        if bool((self.fq_diag <= 0).any()):
            raise ValueError(f"FlatQuantLinear {self.name}: `fq_diag` must be positive.")
        if bool((self.fq_act_clip < 0).any()) or bool((self.fq_act_clip > 1).any()):
            raise ValueError(f"FlatQuantLinear {self.name}: `fq_act_clip` must lie in [0, 1].")
        bias = getattr(self, "bias", None)
        if bias is not None and not bool(torch.isfinite(bias).all()):
            raise ValueError(f"FlatQuantLinear {self.name}: bias must be finite.")
        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    def _decoded_rows(self, start: int, stop: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return decode_weight(
            self.fq_codes[start:stop],
            self.fq_scales[start:stop],
            in_features=self.in_features,
            group_size=self.requested_group_size,
            bits=self.bits,
            dtype=dtype,
            validate=False,
        )

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode the transformed ``[out, in]`` weight (not the effective weight)."""

        dtype = torch.float32 if dtype is None else dtype
        self._validate_loaded_state()
        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        if rows_per_tile >= self.out_features:
            return self._decoded_rows(0, self.out_features, dtype=dtype)
        out = torch.empty(
            (self.out_features, self.in_features),
            dtype=dtype,
            device=self.fq_codes.device,
        )
        for start in range(0, self.out_features, rows_per_tile):
            stop = min(start + rows_per_tile, self.out_features)
            out[start:stop] = self._decoded_rows(start, stop, dtype=dtype)
        return out

    def effective_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Return the model-frame weight ``B @ P^T @ diag`` used by forward."""

        dtype = torch.float32 if dtype is None else dtype
        transformed = self.dequantize_weight(torch.float32)
        left = self.fq_left.to(torch.float32)
        right = self.fq_right.to(torch.float32)
        diag = self.fq_diag.to(torch.float32)
        with fp32_epilogue_context(transformed.device.type):
            projected = kron_right(transformed, left.T, right.T)
            return (projected * diag).to(dtype)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        empty = self.empty_linear_output(x)
        if empty is not None:
            return empty
        rows = self.input_rows(x)
        if x.shape[-1] != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__}({self.name}) expected input width {self.in_features}, got {x.shape[-1]}."
            )
        if not self._packed_validated:
            self._validate_loaded_state()
        dtype = x.dtype
        flat = x.reshape(rows, self.in_features)
        with fp32_epilogue_context(x.device.type):
            diag = self.fq_diag.to(torch.float32)
            left = self.fq_left.to(torch.float32)
            right = self.fq_right.to(torch.float32)
            transformed = kron_right(flat, left, right, scale=diag, out_dtype=torch.float32)
            if self.a_bits < 16:
                clip = self.fq_act_clip.float()
                _quantize_activation_rows_inplace(
                    transformed,
                    self.a_bits,
                    clip[0],
                    clip[1],
                    tile_elements=self.ACTIVATION_TILE_VALUES,
                )
            rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
            bias = getattr(self, "bias", None)
            out = torch.empty(
                (rows, self.out_features),
                dtype=dtype,
                device=x.device,
            )
            for start in range(0, self.out_features, rows_per_tile):
                stop = min(start + rows_per_tile, self.out_features)
                weight = self._decoded_rows(start, stop, dtype=torch.float32)
                y = torch.nn.functional.linear(transformed, weight)
                if bias is not None:
                    y.add_(bias[start:stop].to(torch.float32))
                out[:, start:stop] = y
                del weight, y
            del transformed
        return out.reshape(*x.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, a_bits={self.a_bits}, group_size={self.requested_group_size}, "
            f"sym={self.sym}, bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["FlatQuantLinear"]
