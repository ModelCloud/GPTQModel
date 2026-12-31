# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ReCast linear layer for the ``recast-uniform-v1`` packed layout.

The module stores packed uniform codes, FP16 per-group scales and, for the
asymmetric grid, FP16 zero points.  It never retains a dense decoded weight:
``forward`` decodes bounded output-row tiles in FP32, runs the reduction in
FP32 and adds the canonical FP32 bias once before casting back.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.recast_codec import (
    decode_recast_weight,
    recast_group_count,
    recast_mode_for,
    recast_packed_bytes,
    validate_recast_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import recast_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


_RECAST_BITS = (2, 3, 4)
_RECAST_MODES = ("signed", "asymmetric", "ternary")


class ReCastLinear(WeightOnlyQuantLinear):
    """ReCast uniform group-grid linear (portable Torch decode)."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "recast_codes",
        "recast_scales",
        "recast_zeros",
    )
    CHECKPOINT_REQUIRED_BUFFERS = ("recast_codes", "recast_scales")


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.RECAST_TORCH,),
        methods=(METHOD.RECAST,),
        formats={FORMAT.RECAST: 100},
        bits=tuple(_RECAST_BITS),
        desc_act=(False,),
        sym=(True, False),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="ReCast decodes uniform tiles inside forward.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "recast"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    # Keep the canonical linear bias in FP32 across dtype moves; the module
    # adds it in the wide accumulator exactly once.
    MODEL_DTYPE_BUFFERS = ()

    # At most 2^20 FP32 values of decoded weight per tile.
    DECODE_TILE_VALUES = 1 << 20

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return recast_tensor_rules(module_config)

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
        )

    @classmethod
    def _validate(
        cls,
        bits: int = 2,
        group_size: int = 128,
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
        if isinstance(group_size, bool) or not isinstance(group_size, int):
            return False, NotImplementedError(
                f"{cls} only supports `-1` or a positive group_size: actual group_size = `{group_size}`"
            )
        if group_size == 0 or group_size < -1:
            return False, NotImplementedError(
                f"{cls} only supports `-1` or a positive group_size: actual group_size = `{group_size}`"
            )
        if bits not in _RECAST_BITS:
            return False, NotImplementedError(
                f"{cls} only supports bits `{list(_RECAST_BITS)}`: actual bits = `{bits}`"
            )
        if sym not in (True, False):
            return False, NotImplementedError(
                f"{cls} only supports sym `[True, False]`: actual sym = `{sym}`"
            )
        return True, None

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = 128,
        desc_act: bool = False,
        sym: bool = True,
        format: FORMAT = FORMAT.RECAST,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.RECAST_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
        recast_mode: Optional[str] = None,
        ternary: Optional[bool] = None,
        **kwargs,
    ):
        del lm_head_name
        requested_group_size = int(group_size)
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
            desc_act=bool(desc_act),
            sym=bool(sym),
            in_features=int(in_features),
            out_features=int(out_features),
            pack_dtype=pack_dtype,
            dtype=dtype,
            adapter=adapter,
        )
        if err is not None:
            raise err
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = requested_group_size
        self.group_size = (
            self.in_features
            if self.requested_group_size <= 0
            else self.requested_group_size
        )
        self.desc_act = bool(desc_act)
        self.sym = bool(sym)
        if recast_mode is not None:
            if recast_mode not in _RECAST_MODES:
                raise ValueError(
                    f"ReCastLinear: recast_mode must be one of {_RECAST_MODES}, "
                    f"got {recast_mode!r}."
                )
            if ternary is not None and bool(ternary) != (recast_mode == "ternary"):
                raise ValueError(
                    f"ReCastLinear: ternary={ternary!r} conflicts with "
                    f"recast_mode={recast_mode!r}."
                )
            if recast_mode == "ternary" and self.bits != 2:
                raise ValueError(
                    "ReCastLinear: ternary mode requires bits=2, "
                    f"got bits={self.bits}."
                )
            resolved_mode = recast_mode
        else:
            resolved_mode = recast_mode_for(
                sym=self.sym,
                ternary=bool(ternary) if ternary is not None else False,
                bits=self.bits,
            )
        self.recast_mode = resolved_mode
        self.ternary = self.recast_mode == "ternary"
        self._packed_validated = False
        if register_buffers:
            self._allocate_buffers(bias=bias)
        elif not bias:
            self.bias = None
        if self.recast_mode != "asymmetric":
            self.recast_zeros = None

    def checkpoint_required_buffers(self):
        required = super().checkpoint_required_buffers()
        if self.recast_mode == "asymmetric":
            return tuple(required) + ("recast_zeros",)
        return tuple(required)

    # ------------------------------------------------------------------ buffers
    def _allocate_buffers(self, *, bias: bool) -> None:
        n, k = self.out_features, self.in_features
        device = getattr(self, "device", None)
        if not isinstance(device, (torch.device, str)):
            device = torch.get_default_device()
        with torch.inference_mode(False):
            self.register_buffer(
                "recast_codes",
                torch.zeros(
                    (n, recast_packed_bytes(k, self.bits, self.recast_mode)),
                    dtype=torch.uint8,
                    device=device,
                ),
            )
            groups = recast_group_count(k, self.requested_group_size)
            self.register_buffer(
                "recast_scales",
                torch.ones((n, groups), dtype=torch.float16, device=device),
            )
            if self.recast_mode == "asymmetric":
                self.register_buffer(
                    "recast_zeros",
                    torch.ones((n, groups), dtype=torch.float16, device=device),
                )
            else:
                self.recast_zeros = None
            if bias:
                self.register_buffer(
                    "bias", torch.zeros(n, dtype=torch.float32, device=device)
                )
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """ReCast keeps no decoded weight cache; nothing to clear."""

    # ------------------------------------------------------------------ packing
    def pack(self, linear: nn.Module = None, *, recast_result=None, **kwargs):
        """Copy a :class:`ReCastQuantResult` payload into the buffers."""

        del kwargs
        if recast_result is None:
            raise ValueError(
                "ReCastLinear.pack requires a `recast_result` from the ReCast quantizer."
            )
        if int(recast_result.bits) != int(self.bits):
            raise ValueError(
                f"ReCastLinear `{self.name}`: built for {self.bits}-bit codes but the "
                f"result is {recast_result.bits}-bit."
            )
        if int(recast_result.in_features) != self.in_features:
            raise ValueError(
                f"ReCastLinear `{self.name}`: in_features {self.in_features} != "
                f"result {recast_result.in_features}."
            )
        if int(recast_result.out_features) != self.out_features:
            raise ValueError(
                f"ReCastLinear `{self.name}`: out_features {self.out_features} != "
                f"result {recast_result.out_features}."
            )
        if int(recast_result.group_size) != self.requested_group_size:
            raise ValueError(
                f"ReCastLinear `{self.name}`: group_size {self.requested_group_size} != "
                f"result {recast_result.group_size}."
            )
        if getattr(recast_result, "mode", self.recast_mode) != self.recast_mode:
            raise ValueError(
                f"ReCastLinear `{self.name}`: recast_mode {self.recast_mode} != "
                f"result {getattr(recast_result, 'mode', None)}."
            )
        validate_recast_tensors(
            recast_result.codes,
            recast_result.scales,
            recast_result.zeros,
            in_features=self.in_features,
            group_size=self.requested_group_size,
            bits=self.bits,
            mode=self.recast_mode,
            out_features=self.out_features,
        )
        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"ReCastLinear `{self.name}`: bias must have {self.out_features} entries."
                )
            if hasattr(self, "recast_codes") and self.bias is None:
                raise ValueError(
                    f"ReCastLinear `{self.name}`: received a bias but was built without one."
                )
            source = bias.detach().to(dtype=torch.float64)
            stored_bias = source.to(dtype=torch.float32)
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError(f"ReCastLinear `{getattr(self, 'name', '')}`: bias must be finite.")
            if not torch.equal(stored_bias.to(torch.float64), source):
                raise ValueError(
                    f"ReCastLinear `{getattr(self, 'name', '')}`: bias values cannot be stored exactly as float32."
                )
        stored_scales = recast_result.scales.to(dtype=torch.float16)
        if recast_result.scales.dtype != torch.float16:
            valid = torch.isfinite(stored_scales) & (stored_scales != 0)
            if not bool(valid.all()):
                raise ValueError(f"ReCastLinear `{self.name}`: scales must be finite and non-zero in float16.")
        zeros = recast_result.zeros
        if not hasattr(self, "recast_codes"):
            self._allocate_buffers(bias=bias is not None)
        if self.recast_mode == "asymmetric" and getattr(self, "recast_zeros", None) is None:
            raise ValueError(f"ReCastLinear `{self.name}`: missing recast_zeros buffer.")
        self._packed_validated = False
        device = self.recast_codes.device
        self.recast_codes.data.copy_(recast_result.codes.to(device=device))
        self.recast_scales.data.copy_(stored_scales.to(device=device))
        if self.recast_mode == "asymmetric":
            self.recast_zeros.data.copy_(zeros.to(device=device))
        if stored_bias is not None:
            self.bias.data.copy_(stored_bias.to(device=device))
        self._packed_validated = True
        self.clear_weight_cache()

    # ------------------------------------------------------------------ validation
    def _load_from_state_dict(self, *args, **kwargs):
        # Direct state-dict loading can bypass post_init, including assign=True.
        self._packed_validated = False
        super()._load_from_state_dict(*args, **kwargs)

    def _validate_loaded_state(self) -> None:
        self._packed_validated = False
        if self.checkpoint_payload_is_meta():
            return
        validate_recast_tensors(
            self.recast_codes,
            self.recast_scales,
            getattr(self, "recast_zeros", None)
            if self.recast_mode == "asymmetric"
            else None,
            in_features=self.in_features,
            group_size=self.requested_group_size,
            bits=self.bits,
            mode=self.recast_mode,
            out_features=self.out_features,
            strict_scale_dtype=True,
        )
        bias = getattr(self, "bias", None)
        if bias is not None and not bool(torch.isfinite(bias).all()):
            raise ValueError(f"ReCastLinear `{getattr(self, 'name', '')}`: bias must be finite.")

        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    # ------------------------------------------------------------------ decode
    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode ``[out_features, in_features]`` in wide precision."""

        dtype = torch.float32 if dtype is None else dtype
        decoded = decode_recast_weight(
            self.recast_codes,
            self.recast_scales,
            getattr(self, "recast_zeros", None)
            if self.recast_mode == "asymmetric"
            else None,
            in_features=self.in_features,
            group_size=self.requested_group_size,
            bits=self.bits,
            mode=self.recast_mode,
            dtype=torch.float64,
            out_features=self.out_features,
        )
        return decoded.to(dtype)

    def _decoded_rows(self, start: int, stop: int) -> torch.Tensor:
        zeros = None
        if self.recast_mode == "asymmetric":
            zeros = getattr(self, "recast_zeros", None)[start:stop]
        return decode_recast_weight(
            self.recast_codes[start:stop],
            self.recast_scales[start:stop],
            zeros,
            in_features=self.in_features,
            group_size=self.requested_group_size,
            bits=self.bits,
            mode=self.recast_mode,
            dtype=torch.float32,
            out_features=stop - start,
            validate=False,
        )

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        empty = self.empty_linear_output(x)
        if empty is not None:
            return empty
        rows = self.input_rows(x)
        if x.shape[-1] != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__}({getattr(self, 'name', '')}) expected input width "
                f"{self.in_features}, got {x.shape[-1]}."
            )
        if not self._packed_validated:
            self._validate_loaded_state()
        dtype = x.dtype
        flat = x.reshape(rows, self.in_features).to(torch.float32)
        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        if self.out_features <= rows_per_tile:
            with fp32_epilogue_context(x.device.type):
                weight = self._decoded_rows(0, self.out_features)
                out = torch.nn.functional.linear(flat, weight)
                if self.bias is not None:
                    out = out + self.bias
                del weight
            del flat
            return out.reshape(*x.shape[:-1], self.out_features).to(dtype)
        # Stage each wide tile directly into the visible output instead of
        # retaining every tile for a second full-size concatenation.
        out = torch.empty(
            (rows, self.out_features), dtype=dtype, device=x.device
        )
        with fp32_epilogue_context(x.device.type):
            for start in range(0, self.out_features, rows_per_tile):
                stop = min(start + rows_per_tile, self.out_features)
                weight = self._decoded_rows(start, stop)
                y = torch.nn.functional.linear(flat, weight)
                if self.bias is not None:
                    y = y + self.bias[start:stop]
                out[:, start:stop].copy_(y)
                del weight, y
        del flat
        return out.reshape(*x.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.requested_group_size}, "
            f"mode={self.recast_mode!r}, bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["ReCastLinear"]
