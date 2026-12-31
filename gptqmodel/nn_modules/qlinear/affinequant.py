# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AffineQuant linear layer for the ``affinequant-v1`` packed layout.

Each projection stores the packed codes of the transformed weight
``W @ A.T`` together with FP16 scales/zero points, the FP16 inverse
``A^-1``, the FP16 input shift and the folded FP32 bias.  ``forward`` applies
the inverse transform to the input in FP32 and decodes the weight in bounded
output-row tiles, so no dense decoded weight is retained.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.affinequant_codec import (
    AFFINEQUANT_LAYOUT_VERSION,
    SUPPORTED_BITS,
    decode_weight,
    group_count,
    packed_bytes,
    packed_zero_bytes,
    validate_layout_version,
    validate_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import affinequant_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


class AffineQuantLinear(WeightOnlyQuantLinear):
    """Portable Torch AffineQuant projection."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "aq_bias",
        "aq_codes",
        "aq_scales",
        "aq_zeros",
        "aq_inverse",
        "aq_shift",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "aq_codes",
        "aq_scales",
        "aq_inverse",
        "aq_shift",
    )


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AFFINEQUANT_TORCH,),
        methods=(METHOD.AFFINEQUANT,),
        formats={FORMAT.AFFINEQUANT: 100},
        bits=tuple(SUPPORTED_BITS),
        desc_act=(False,),
        sym=(True, False),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="AffineQuant decodes codes and applies the inverse transform per tile in forward.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "affinequant"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    # The folded bias stays FP32; the inverse transform is applied in FP32.
    MODEL_DTYPE_BUFFERS = ()

    DECODE_TILE_VALUES = 1 << 20
    TRANSFORM_TILE_VALUES = 1 << 23
    MIN_INVERSE_TILE_VALUES = 1 << 23
    INVERSE_TILE_VALUES = 1 << 25

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return affinequant_tensor_rules(module_config)

    def checkpoint_required_buffers(self):
        # ``aq_zeros`` is required only for asymmetric grids, and ``aq_bias``
        # only for projections that did not own a canonical bias parameter.
        required = super().checkpoint_required_buffers()
        if not self.sym and "aq_zeros" not in required:
            required = required + ("aq_zeros",)
        if getattr(self, "bias", None) is None and "aq_bias" not in required:
            if not getattr(self, "_has_bias", False):
                required = required + ("aq_bias",)
        return required

    @classmethod
    def validate(
        cls,
        bits: int,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = False,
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
        bits: int = 4,
        group_size: int = 128,
        desc_act: bool = False,
        sym: bool = False,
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
        if isinstance(bits, bool) or bits not in SUPPORTED_BITS:
            return False, NotImplementedError(
                f"{cls} only supports bits `{list(SUPPORTED_BITS)}`: actual bits = `{bits}`"
            )
        if sym not in (True, False):
            return False, NotImplementedError(f"{cls} only supports sym `[True, False]`: actual sym = `{sym}`")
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
        group_size: int = 128,
        desc_act: bool = False,
        sym: bool = False,
        format: FORMAT = FORMAT.AFFINEQUANT,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.AFFINEQUANT_TORCH,
        layout_version: str = AFFINEQUANT_LAYOUT_VERSION,
        use_matrix: bool = True,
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
        )
        if err is not None:
            raise err
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = requested_group_size
        self.group_size = self.in_features if self.requested_group_size <= 0 else self.requested_group_size
        self.desc_act = bool(desc_act)
        self.sym = bool(sym)
        self.layout_version = validate_layout_version(layout_version)
        if not isinstance(use_matrix, bool):
            raise TypeError(f"AffineQuantLinear `{name}`: use_matrix must be a bool, got {use_matrix!r}.")
        self.use_matrix = use_matrix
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
                "aq_codes",
                torch.zeros(
                    (rows, packed_bytes(columns, self.bits)),
                    dtype=torch.uint8,
                    device=device,
                ),
            )
            self.register_buffer(
                "aq_scales",
                torch.ones((rows, groups), dtype=torch.float16, device=device),
            )
            if not self.sym:
                self.register_buffer(
                    "aq_zeros",
                    torch.zeros(
                        (rows, packed_zero_bytes(groups, self.bits)),
                        dtype=torch.uint8,
                        device=device,
                    ),
                )
            if self.inverse_is_diagonal:
                self.register_buffer(
                    "aq_inverse",
                    torch.ones(columns, dtype=torch.float16, device=device),
                )
            else:
                self.register_buffer(
                    "aq_inverse",
                    torch.eye(columns, dtype=torch.float16, device=device),
                )
            self.register_buffer(
                "aq_shift",
                torch.zeros(columns, dtype=torch.float16, device=device),
            )
            if bias:
                self.__dict__.pop("bias", None)
                self.register_buffer("bias", torch.zeros(rows, dtype=torch.float32, device=device))
            else:
                self.bias = None
                self.__dict__.pop("aq_bias", None)
                self.register_buffer(
                    "aq_bias",
                    torch.zeros(rows, dtype=torch.float32, device=device),
                )

    def clear_weight_cache(self) -> None:
        """AffineQuant keeps no decoded weight cache; nothing to clear."""

    @property
    def inverse_is_diagonal(self) -> bool:
        return not self.use_matrix

    def pack(self, linear: nn.Module = None, *, affinequant_result=None, **kwargs):
        """Copy an ``AffineQuantQuantResult`` payload into the persistent buffers."""

        del kwargs
        if affinequant_result is None:
            raise ValueError("AffineQuantLinear.pack requires an `affinequant_result`.")
        result = affinequant_result
        if int(result.bits) != int(self.bits):
            raise ValueError(
                f"AffineQuantLinear `{self.name}`: built for {self.bits}-bit codes "
                f"but the result is {result.bits}-bit."
            )
        if int(result.in_features) != self.in_features:
            raise ValueError(
                f"AffineQuantLinear `{self.name}`: in_features {self.in_features} != result {result.in_features}."
            )
        if int(result.out_features) != self.out_features:
            raise ValueError(
                f"AffineQuantLinear `{self.name}`: out_features {self.out_features} != result {result.out_features}."
            )
        if int(result.group_size) != self.requested_group_size:
            raise ValueError(
                f"AffineQuantLinear `{self.name}`: group_size {self.requested_group_size} != "
                f"result {result.group_size}."
            )
        if bool(result.sym) != self.sym:
            raise ValueError(f"AffineQuantLinear `{self.name}`: sym {self.sym} != result {result.sym}.")
        if result.layout_version != self.layout_version:
            raise ValueError(
                f"AffineQuantLinear `{self.name}`: layout_version {self.layout_version!r} != "
                f"result {result.layout_version!r}."
            )
        if bool(result.use_matrix) != self.use_matrix:
            raise ValueError(
                f"AffineQuantLinear `{self.name}`: use_matrix {self.use_matrix} != "
                f"result {result.use_matrix}."
            )
        validate_tensors(
            result.codes,
            result.scales,
            result.zeros,
            in_features=self.in_features,
            out_features=self.out_features,
            group_size=self.requested_group_size,
            bits=self.bits,
            sym=self.sym,
        )
        inverse = result.inverse
        shift = result.shift
        expected_inverse_shape = (
            (self.in_features,) if self.inverse_is_diagonal else (self.in_features, self.in_features)
        )
        if tuple(inverse.shape) != expected_inverse_shape:
            raise ValueError(
                f"AffineQuantLinear `{self.name}`: inverse must be "
                f"{expected_inverse_shape}, got {tuple(inverse.shape)}."
            )
        if tuple(shift.shape) != (self.in_features,):
            raise ValueError(
                f"AffineQuantLinear `{self.name}`: shift must have {self.in_features} "
                f"entries, got {tuple(shift.shape)}."
            )
        if not bool(torch.isfinite(inverse).all()) or not bool(torch.isfinite(shift).all()):
            raise ValueError("AffineQuantLinear `" + self.name + "`: inverse transform and shift must be finite.")
        inverse_fp16 = inverse.to(dtype=torch.float16)
        shift_fp16 = shift.to(dtype=torch.float16)
        if not bool(torch.isfinite(inverse_fp16).all()):
            raise ValueError(
                "AffineQuantLinear `" + self.name + "`: inverse transform is not representable in float16."
            )
        if self.inverse_is_diagonal and bool((inverse_fp16 == 0).any()):
            raise ValueError(
                "AffineQuantLinear `" + self.name + "`: diagonal inverse must not underflow to zero."
            )
        if not bool(torch.isfinite(shift_fp16).all()):
            raise ValueError("AffineQuantLinear `" + self.name + "`: shift is not representable in float16.")
        stored_bias = result.bias
        if stored_bias is not None:
            if tuple(stored_bias.shape) != (self.out_features,):
                raise ValueError(f"AffineQuantLinear `{self.name}`: bias must have {self.out_features} entries.")
            stored_bias = stored_bias.to(dtype=torch.float32)
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError(f"AffineQuantLinear `{self.name}`: bias must be finite in float32.")
        if not hasattr(self, "aq_codes"):
            self._allocate_buffers(bias=self._has_bias)
        device = self.aq_codes.device
        self.aq_codes.data.copy_(result.codes.to(device=device))
        self.aq_scales.data.copy_(result.scales.to(device=device))
        if self.sym:
            if result.zeros is not None and int(result.zeros.numel()) != 0:
                raise ValueError(f"AffineQuantLinear '{self.name}': symmetric grid must not carry zero points.")
        else:
            if result.zeros is None:
                raise ValueError(f"AffineQuantLinear `{self.name}`: asymmetric grid requires zero points.")
            self.aq_zeros.data.copy_(result.zeros.to(device=device))
        self.aq_inverse.data.copy_(inverse_fp16.to(device=device))
        self.aq_shift.data.copy_(shift_fp16.to(device=device))
        if getattr(self, "bias", None) is not None:
            if stored_bias is not None:
                self.bias.data.copy_(stored_bias.to(device=device))
            else:
                self.bias.data.zero_()
        elif stored_bias is not None:
            self.aq_bias.data.copy_(stored_bias.to(device=device))
        elif getattr(self, "aq_bias", None) is not None:
            self.aq_bias.data.zero_()
        self._packed_validated = False
        self.clear_weight_cache()

    def _load_from_state_dict(self, *args, **kwargs):
        self._packed_validated = False
        super()._load_from_state_dict(*args, **kwargs)

    def _validate_loaded_state(self) -> None:
        self._packed_validated = False
        if self.checkpoint_payload_is_meta():
            return
        validate_layout_version(self.layout_version)
        if not isinstance(self.use_matrix, bool):
            raise TypeError(f"AffineQuantLinear `{self.name}`: use_matrix must be a bool.")
        zeros = None if self.sym else getattr(self, "aq_zeros", None)
        validate_tensors(
            self.aq_codes,
            self.aq_scales,
            zeros,
            in_features=self.in_features,
            out_features=self.out_features,
            group_size=self.requested_group_size,
            bits=self.bits,
            sym=self.sym,
        )
        expected_inverse_shape = (
            (self.in_features,) if self.inverse_is_diagonal else (self.in_features, self.in_features)
        )
        if tuple(self.aq_inverse.shape) != expected_inverse_shape:
            raise ValueError(
                f"AffineQuantLinear `{self.name}`: inverse transform must have shape "
                f"{expected_inverse_shape}, got {tuple(self.aq_inverse.shape)}."
            )
        if tuple(self.aq_shift.shape) != (self.in_features,):
            raise ValueError(
                "AffineQuantLinear `" + self.name + "`: shift must have " + str(self.in_features) + " entries."
            )
        if self.aq_inverse.dtype != torch.float16 or self.aq_shift.dtype != torch.float16:
            raise ValueError("AffineQuantLinear `" + self.name + "`: inverse and shift must be stored as float16.")
        if not bool(torch.isfinite(self.aq_inverse).all()):
            raise ValueError("AffineQuantLinear `" + self.name + "`: inverse transform must be finite.")
        if self.inverse_is_diagonal and bool((self.aq_inverse == 0).any()):
            raise ValueError("AffineQuantLinear `" + self.name + "`: diagonal inverse must not be zero.")
        if not bool(torch.isfinite(self.aq_shift).all()):
            raise ValueError("AffineQuantLinear `" + self.name + "`: shift must be finite.")
        bias = getattr(self, "bias", None)
        if bias is not None and not bool(torch.isfinite(bias).all()):
            raise ValueError("AffineQuantLinear `" + self.name + "`: bias must be finite.")
        aq_bias = getattr(self, "aq_bias", None)
        if aq_bias is not None and not bool(torch.isfinite(aq_bias).all()):
            raise ValueError("AffineQuantLinear `" + self.name + "`: folded bias must be finite.")
        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    def _decoded_rows(self, start: int, stop: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        zeros = None if self.sym else self.aq_zeros[start:stop]
        return decode_weight(
            self.aq_codes[start:stop],
            self.aq_scales[start:stop],
            zeros,
            in_features=self.in_features,
            group_size=self.requested_group_size,
            bits=self.bits,
            sym=self.sym,
            dtype=dtype,
            validate=False,
        )

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode the transformed ``[out, in]`` weight (not the effective weight)."""

        dtype = torch.float32 if dtype is None else dtype
        self._validate_loaded_state()
        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        decoded = torch.empty(
            (self.out_features, self.in_features),
            dtype=dtype,
            device=self.aq_codes.device,
        )
        for start in range(0, self.out_features, rows_per_tile):
            stop = min(start + rows_per_tile, self.out_features)
            decoded[start:stop] = self._decoded_rows(start, stop, dtype=dtype)
        return decoded

    def effective_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Return the model-frame weight ``B @ A^-T`` used by ``forward``."""

        dtype = torch.float32 if dtype is None else dtype
        transformed = self.dequantize_weight(torch.float32)
        inverse = self.aq_inverse.to(torch.float32)
        with fp32_epilogue_context(inverse.device.type):
            if self.inverse_is_diagonal:
                return transformed.mul(inverse).to(dtype)
            return (transformed @ inverse.T).to(dtype)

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
        device = x.device
        with fp32_epilogue_context(x.device.type):
            shift = self.aq_shift.to(torch.float32)
            transformed = torch.empty(
                (rows, self.in_features),
                dtype=torch.float32,
                device=device,
            )
            row_chunk = max(1, self.TRANSFORM_TILE_VALUES // max(1, self.in_features))
            if self.inverse_is_diagonal:
                inverse = self.aq_inverse.to(torch.float32)
                for row_start in range(0, rows, row_chunk):
                    row_stop = min(row_start + row_chunk, rows)
                    work = flat[row_start:row_stop].to(torch.float32)
                    if flat.dtype == torch.float32:
                        work = work - shift
                    else:
                        work.sub_(shift)
                    work.mul_(inverse)
                    transformed[row_start:row_stop] = work
                    del work
                del inverse
            else:
                inverse_budget = min(
                    self.INVERSE_TILE_VALUES,
                    max(self.MIN_INVERSE_TILE_VALUES, (self.in_features * self.in_features) // 8),
                )
                inverse_columns = max(1, inverse_budget // max(1, self.in_features))
                for column_start in range(0, self.in_features, inverse_columns):
                    column_stop = min(column_start + inverse_columns, self.in_features)
                    inverse_tile = self.aq_inverse[:, column_start:column_stop].to(torch.float32)
                    for row_start in range(0, rows, row_chunk):
                        row_stop = min(row_start + row_chunk, rows)
                        work = flat[row_start:row_stop].to(torch.float32)
                        if flat.dtype == torch.float32:
                            work = work - shift
                        else:
                            work.sub_(shift)
                        transformed[row_start:row_stop, column_start:column_stop] = work @ inverse_tile
                        del work
                    del inverse_tile
            rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
            bias = self.bias if getattr(self, "bias", None) is not None else getattr(self, "aq_bias", None)
            out = torch.empty(
                (rows, self.out_features),
                dtype=dtype,
                device=device,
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
            f"bits={self.bits}, group_size={self.requested_group_size}, "
            f"sym={self.sym}, bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["AffineQuantLinear"]
