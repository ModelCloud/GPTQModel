# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MixLLM mixed-precision linear layer for the ``mixllm-v1`` layout."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.mixllm_codec import (
    HIGH_BITS,
    LAYOUT_ID,
    LOW_BITS,
    decode_w4_codes,
    decode_w8_codes,
    group_count,
    pack_w4_codes,
    packed_w4_bytes,
    unpack_w4_codes,
    validate_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import mixllm_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


class MixLLMLinear(WeightOnlyQuantLinear):
    """Output-channel mixed-precision linear (portable Torch tile decode)."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "mixllm_w4_codes",
        "mixllm_w4_scales",
        "mixllm_w4_zeros",
        "mixllm_w8_codes",
        "mixllm_w8_scales",
        "mixllm_w4_indices",
        "mixllm_w8_indices",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "mixllm_w4_codes",
        "mixllm_w4_scales",
        "mixllm_w4_zeros",
        "mixllm_w8_codes",
        "mixllm_w8_scales",
        "mixllm_w4_indices",
        "mixllm_w8_indices",
    )
    VARIABLE_SHAPE_BUFFERS = (
        "mixllm_w4_codes",
        "mixllm_w4_scales",
        "mixllm_w4_zeros",
        "mixllm_w8_codes",
        "mixllm_w8_scales",
        "mixllm_w4_indices",
        "mixllm_w8_indices",
    )


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.MIXLLM_TORCH,),
        methods=(METHOD.MIXLLM,),
        formats={FORMAT.MIXLLM: 100},
        bits=(LOW_BITS,),
        desc_act=(False,),
        sym=(False,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="MixLLM decodes packed mixed-precision rows per tile inside forward.",
        in_features_divisible_by=(128,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "mixllm"
    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    MODEL_DTYPE_BUFFERS = ()
    DECODE_TILE_VALUES = 1 << 20
    ACTIVATION_CHUNK_VALUES = 16 << 20
    DECODE_ROW_LIMIT = 16

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return mixllm_tensor_rules(module_config)

    @classmethod
    def validate(
        cls,
        bits: int,
        group_size: int = 128,
        desc_act: bool = False,
        sym: bool = False,
        in_features=None,
        out_features=None,
        pack_dtype=None,
        dtype=None,
        dynamic=None,
        device=None,
        trainable=None,
        adapter=None,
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
        )
        if not ok:
            return ok, err
        if bits != LOW_BITS:
            return False, NotImplementedError(f"{cls} only supports bits {LOW_BITS}, got {bits}.")
        if group_size not in (128,):
            return False, NotImplementedError(f"{cls} only supports group_size 128, got {group_size}.")
        if desc_act not in (False, None):
            return False, NotImplementedError(f"{cls} only supports desc_act=False.")
        if sym not in (False, None):
            return False, NotImplementedError(f"{cls} uses asymmetric 4-bit grids; sym must be False.")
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
        format: FORMAT = FORMAT.MIXLLM,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.MIXLLM_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
        layout_version: str = LAYOUT_ID,
        high_bits: int = HIGH_BITS,
        high_percent: float = 10.0,
        **kwargs,
    ):
        del lm_head_name, high_bits, high_percent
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
            group_size=int(group_size),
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
        if layout_version != LAYOUT_ID:
            raise ValueError(f"MixLLMLinear: layout_version must be {LAYOUT_ID!r}, got {layout_version!r}.")
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = int(group_size)
        self.group_size = self.requested_group_size
        self.desc_act = bool(desc_act)
        self.sym = bool(sym)
        self.layout_version = layout_version
        self._packed_validated = False
        if register_buffers:
            self._allocate_buffers(bias=bias, low_rows=int(out_features), high_rows=0, bias_dtype=bias_dtype)
        elif not bias:
            self.bias = None

    def _allocate_buffers(self, *, bias: bool, low_rows: int, high_rows: int, bias_dtype=None):
        n, k = self.out_features, self.in_features
        groups = group_count(k, self.group_size)
        device = getattr(self, "device", None)
        if not isinstance(device, (torch.device, str)):
            device = torch.get_default_device()
        with torch.inference_mode(False):
            self.register_buffer(
                "mixllm_w4_codes",
                torch.zeros((low_rows, packed_w4_bytes(k)), dtype=torch.uint8, device=device),
            )
            self.register_buffer(
                "mixllm_w4_scales",
                torch.ones((low_rows, groups), dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "mixllm_w4_zeros",
                torch.zeros((low_rows, groups), dtype=torch.uint8, device=device),
            )
            self.register_buffer(
                "mixllm_w8_codes",
                torch.zeros((high_rows, k), dtype=torch.int8, device=device),
            )
            self.register_buffer(
                "mixllm_w8_scales",
                torch.ones((high_rows, groups), dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "mixllm_w4_indices",
                torch.arange(low_rows, dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "mixllm_w8_indices",
                torch.arange(high_rows, dtype=torch.int32, device=device),
            )
            if bias:
                dtype = bias_dtype if bias_dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
                self.register_buffer("bias", torch.zeros(n, dtype=dtype, device=device))
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """MixLLM retains no decoded weight cache."""

    def pack(self, linear: nn.Module = None, *, mixllm_result=None, **kwargs):
        del kwargs
        if mixllm_result is None:
            raise ValueError("MixLLMLinear.pack requires a `mixllm_result`.")
        if int(mixllm_result.in_features) != self.in_features or int(mixllm_result.out_features) != self.out_features:
            raise ValueError("MixLLMLinear: result dimensions do not match the module.")
        low_rows = int(mixllm_result.low_indices.numel())
        high_rows = int(mixllm_result.high_indices.numel())
        if low_rows + high_rows != self.out_features:
            raise ValueError("MixLLMLinear: result row indices do not cover out_features.")
        if int(mixllm_result.group_size) != self.group_size:
            raise ValueError("MixLLMLinear: result group_size does not match the module.")
        if int(mixllm_result.low_bits) != LOW_BITS or int(mixllm_result.high_bits) != HIGH_BITS:
            raise ValueError("MixLLMLinear: result bit widths do not match the layout.")
        if mixllm_result.layout_version != self.layout_version:
            raise ValueError("MixLLMLinear: result layout_version does not match the module.")
        if mixllm_result.w4_codes.shape != (low_rows, self.in_features):
            raise ValueError("MixLLMLinear: 4-bit source code shape does not match the module.")
        packed_w4 = pack_w4_codes(mixllm_result.w4_codes)
        validate_tensors(
            packed_w4,
            mixllm_result.w4_scales,
            mixllm_result.w4_zeros,
            mixllm_result.w8_codes,
            mixllm_result.w8_scales,
            mixllm_result.low_indices,
            mixllm_result.high_indices,
            in_features=self.in_features,
            out_features=self.out_features,
            group_size=self.group_size,
        )
        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if bias.shape != (self.out_features,) or bias.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError("MixLLMLinear: source bias has an unsupported shape or dtype.")
            if not bool(torch.isfinite(bias).all()):
                raise ValueError("MixLLMLinear: source bias must be finite.")
            stored_bias = bias.detach()
        if hasattr(self, "mixllm_w4_codes"):
            for buffer_name in (
                "mixllm_w4_codes",
                "mixllm_w4_scales",
                "mixllm_w4_zeros",
                "mixllm_w8_codes",
                "mixllm_w8_scales",
                "mixllm_w4_indices",
                "mixllm_w8_indices",
                "bias",
            ):
                self._buffers.pop(buffer_name, None)
        self._allocate_buffers(
            bias=stored_bias is not None,
            low_rows=low_rows,
            high_rows=high_rows,
            bias_dtype=None if stored_bias is None else stored_bias.dtype,
        )
        device = self.mixllm_w4_codes.device
        self.mixllm_w4_codes.data.copy_(packed_w4.to(device))
        self.mixllm_w4_scales.data.copy_(mixllm_result.w4_scales.to(device))
        self.mixllm_w4_zeros.data.copy_(mixllm_result.w4_zeros.to(device))
        self.mixllm_w8_codes.data.copy_(mixllm_result.w8_codes.to(device))
        self.mixllm_w8_scales.data.copy_(mixllm_result.w8_scales.to(device))
        self.mixllm_w4_indices.data.copy_(mixllm_result.low_indices.to(device))
        self.mixllm_w8_indices.data.copy_(mixllm_result.high_indices.to(device))
        if stored_bias is not None:
            self.bias.copy_(stored_bias.to(device))
        self._packed_validated = True
        self.clear_weight_cache()

    def _load_from_state_dict(self, *args, **kwargs):
        self._packed_validated = False
        super()._load_from_state_dict(*args, **kwargs)

    def _validate_loaded_state(self) -> None:
        self._packed_validated = False
        if self.checkpoint_payload_is_meta():
            return
        validate_tensors(
            self.mixllm_w4_codes,
            self.mixllm_w4_scales,
            self.mixllm_w4_zeros,
            self.mixllm_w8_codes,
            self.mixllm_w8_scales,
            self.mixllm_w4_indices,
            self.mixllm_w8_indices,
            in_features=self.in_features,
            out_features=self.out_features,
            group_size=self.group_size,
        )
        bias = getattr(self, "bias", None)
        if bias is not None and not bool(torch.isfinite(bias).all()):
            raise ValueError(f"{type(self).__name__}({self.name}): bias must be finite.")
        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    def _decode_rows(self, start: int, stop: int, *, high: bool, dtype: torch.dtype) -> torch.Tensor:
        decode_dtype = dtype if dtype in (torch.float32, torch.float64) else torch.float64
        if high:
            codes = self.mixllm_w8_codes[start:stop]
            scales = self.mixllm_w8_scales[start:stop]
            decoded = decode_w8_codes(codes, scales, self.group_size, dtype=decode_dtype)
        else:
            packed = self.mixllm_w4_codes[start:stop]
            codes = unpack_w4_codes(packed, stop - start, self.in_features)
            scales = self.mixllm_w4_scales[start:stop]
            zeros = self.mixllm_w4_zeros[start:stop]
            decoded = decode_w4_codes(codes, scales, zeros, self.group_size, dtype=decode_dtype)
        return decoded if decoded.dtype == dtype else decoded.to(dtype)

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        target = torch.float32 if dtype is None else dtype
        out = torch.empty((self.out_features, self.in_features), dtype=target, device=self.mixllm_w4_codes.device)
        if self.mixllm_w4_indices.numel():
            out.index_copy_(
                0,
                self.mixllm_w4_indices.to(torch.long),
                self._decode_rows(0, self.mixllm_w4_indices.numel(), high=False, dtype=target),
            )
        if self.mixllm_w8_indices.numel():
            out.index_copy_(
                0,
                self.mixllm_w8_indices.to(torch.long),
                self._decode_rows(0, self.mixllm_w8_indices.numel(), high=True, dtype=target),
            )
        return out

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
        row_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        partitions = (
            (self.mixllm_w4_indices, False),
            (self.mixllm_w8_indices, True),
        )
        with fp32_epilogue_context(x.device.type):
            if rows <= self.DECODE_ROW_LIMIT:
                flat = x.reshape(rows, self.in_features).to(torch.float32)
                output = torch.zeros((rows, self.out_features), dtype=torch.float32, device=x.device)
                for indices, high in partitions:
                    count = int(indices.numel())
                    if count == 0:
                        continue
                    for start in range(0, count, row_tile):
                        stop = min(start + row_tile, count)
                        decoded = self._decode_rows(start, stop, high=high, dtype=torch.float32)
                        partial = torch.nn.functional.linear(flat, decoded)
                        output.index_copy_(1, indices[start:stop].to(torch.long), partial)
                        del decoded, partial
                if self.bias is not None:
                    output.add_(self.bias.to(torch.float32))
                return output.to(dtype).reshape(*x.shape[:-1], self.out_features)

            output = torch.empty((rows, self.out_features), dtype=dtype, device=x.device)
            flat_rows = x.reshape(rows, self.in_features)
            bias = None if self.bias is None else self.bias.to(torch.float32)
            chunk_rows = max(
                1,
                min(
                    self.ACTIVATION_CHUNK_VALUES // max(1, self.in_features),
                    self.ACTIVATION_CHUNK_VALUES // max(1, row_tile),
                ),
            )
            for row_start in range(0, rows, chunk_rows):
                row_stop = min(row_start + chunk_rows, rows)
                chunk = flat_rows[row_start:row_stop].to(torch.float32)
                for indices, high in partitions:
                    count = int(indices.numel())
                    if count == 0:
                        continue
                    for start in range(0, count, row_tile):
                        stop = min(start + row_tile, count)
                        index = indices[start:stop].to(torch.long)
                        decoded = self._decode_rows(start, stop, high=high, dtype=torch.float32)
                        partial = torch.nn.functional.linear(chunk, decoded)
                        if bias is not None:
                            partial.add_(bias.index_select(0, index))
                        output[row_start:row_stop].index_copy_(1, index, partial.to(dtype))
                        del decoded, index, partial
                del chunk
        return output.reshape(*x.shape[:-1], self.out_features)
