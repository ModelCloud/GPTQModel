# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SlimLLMLinear: packed variable-width SliM-LLM projection.

The module retains only the group bit map, packed codes, FP16 per-row group
scales/zeros and the canonical FP32 bias.  Forward decodes bounded output-row
tiles in FP32 and releases them after the projection.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.slim_llm_codec import (
    SLIM_LLM_LAYOUT_VERSION,
    SLIM_LLM_SUPPORTED_BITS,
    _build_slim_llm_layout,
    _decode_slim_llm_rows_with_layout,
    _SlimLLMLayout,
    _validate_slim_llm_tensors_layout,
    decode_slim_llm_rows,
    decode_slim_llm_weight,
    group_byte_lengths,
    slim_llm_group_lengths,
    validate_slim_llm_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import slim_llm_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


class SlimLLMLinear(WeightOnlyQuantLinear):
    """SliM-LLM mixed-precision groupwise projection (portable Torch decode)."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "slim_codes",
        "slim_bits",
        "slim_scales",
        "slim_zeros",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "slim_codes",
        "slim_bits",
        "slim_scales",
        "slim_zeros",
    )
    VARIABLE_SHAPE_BUFFERS = ("slim_codes",)


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.SLIM_LLM_TORCH,),
        methods=(METHOD.SLIM_LLM,),
        formats={FORMAT.SLIM_LLM: 100},
        bits=tuple(SLIM_LLM_SUPPORTED_BITS),
        desc_act=(False,),
        sym=(False,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="SliM-LLM unpacks mixed group widths and decodes row tiles inside forward.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "slim_llm"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    MODEL_DTYPE_BUFFERS = ()

    PACK_ARGS = ()
    DECODE_TILE_VALUES = 1 << 20
    PREFILL_TILE_VALUES = 2 << 20
    PREFILL_TILE_SWITCH_ROWS = 512
    DECODE_ROW_LIMIT = 16
    #: FP32 activation elements staged per prefill row chunk (16 MiB).
    ACTIVATION_CHUNK_VALUES = 4 << 20

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return slim_llm_tensor_rules(module_config)

    @classmethod
    def validate(
        cls,
        bits: int,
        group_size: int = 128,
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
        layout_version: str = SLIM_LLM_LAYOUT_VERSION,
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
            layout_version=layout_version,
        )

    @classmethod
    def _validate(
        cls,
        bits: int = 3,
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
        layout_version: str = SLIM_LLM_LAYOUT_VERSION,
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
        if bits not in SLIM_LLM_SUPPORTED_BITS:
            return False, NotImplementedError(
                f"{cls} only supports bits {SLIM_LLM_SUPPORTED_BITS}: actual bits = `{bits}`"
            )
        if desc_act not in (False, None):
            return False, NotImplementedError(
                f"{cls} only supports desc_act `[False]`: actual desc_act = `{desc_act}`"
            )
        if sym is not False:
            return False, NotImplementedError(
                f"{cls} only supports asymmetric grids (`sym=False`): actual sym = `{sym}`"
            )
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
            return False, ValueError(f"{cls}: `group_size` must be a positive integer, got {group_size!r}.")
        if layout_version != SLIM_LLM_LAYOUT_VERSION:
            return False, ValueError(
                f"{cls}: unsupported SliM-LLM layout_version {layout_version!r}; expected {SLIM_LLM_LAYOUT_VERSION!r}."
            )
        for name, value in (("in_features", in_features), ("out_features", out_features)):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                return False, ValueError(f"{cls}: `{name}` must be a positive integer, got {value!r}.")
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
        format: FORMAT = FORMAT.SLIM_LLM,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.SLIM_LLM_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
        layout_version: str = SLIM_LLM_LAYOUT_VERSION,
        **kwargs,
    ):
        del lm_head_name
        in_features = int(in_features)
        out_features = int(out_features)
        super().__init__(
            bits=bits,
            in_features=in_features,
            out_features=out_features,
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
            group_size=group_size,
            desc_act=bool(desc_act),
            sym=bool(sym),
            in_features=in_features,
            out_features=out_features,
            pack_dtype=pack_dtype,
            dtype=dtype,
            adapter=adapter,
            layout_version=layout_version,
        )
        if err is not None:
            raise err
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = int(group_size)
        self.group_size = int(group_size)
        self.desc_act = False
        self.sym = False
        self.layout_version = layout_version
        self._bias_enabled = bool(bias)
        self._packed_validated = False
        if register_buffers:
            self._allocate_buffers(bias=bias)
        elif not bias:
            self.bias = None

    def _max_row_bytes(self) -> int:
        lengths = slim_llm_group_lengths(self.in_features, self.group_size)
        return sum(group_byte_lengths(lengths, [int(self.bits) + 1] * len(lengths)))

    def _allocate_buffers(self, *, bias: bool) -> None:
        n, k = self.out_features, self.in_features
        device = getattr(self, "device", None)
        if not isinstance(device, (torch.device, str)):
            device = torch.get_default_device()
        lengths = slim_llm_group_lengths(k, self.group_size)
        groups = len(lengths)
        with torch.inference_mode(False):
            self.register_buffer(
                "slim_codes",
                torch.zeros((n * self._max_row_bytes(),), dtype=torch.uint8, device=device),
            )
            self.register_buffer(
                "slim_bits",
                torch.full((groups,), int(self.bits), dtype=torch.uint8, device=device),
            )
            self.register_buffer(
                "slim_scales",
                torch.ones((n, groups), dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "slim_zeros",
                torch.zeros((n, groups), dtype=torch.float16, device=device),
            )
            if bias:
                self.register_buffer("bias", torch.zeros(n, dtype=torch.float32, device=device))
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """SliM-LLM retains only packed buffers and canonical bias."""

    def pack(self, linear: nn.Module = None, *, slim_result=None, **kwargs):
        del kwargs
        if slim_result is None:
            raise ValueError("SlimLLMLinear.pack requires a `slim_result` from the SliM-LLM quantizer.")
        result = slim_result
        if int(result.base_bits) != int(self.bits):
            raise ValueError(
                f"SlimLLMLinear `{self.name}`: built for {self.bits}-bit base width but result is {result.base_bits}."
            )
        if int(result.in_features) != self.in_features:
            raise ValueError(
                f"SlimLLMLinear `{self.name}`: in_features {self.in_features} != result {result.in_features}."
            )
        if int(result.out_features) != self.out_features:
            raise ValueError(
                f"SlimLLMLinear `{self.name}`: out_features {self.out_features} != result {result.out_features}."
            )
        if int(result.group_size) != self.group_size:
            raise ValueError(
                f"SlimLLMLinear `{self.name}`: group_size {self.group_size} != result {result.group_size}."
            )
        if result.layout_version != self.layout_version:
            raise ValueError(
                f"SlimLLMLinear `{self.name}`: layout_version {self.layout_version!r} != result {result.layout_version!r}."
            )
        validate_slim_llm_tensors(
            result.codes,
            result.group_bits,
            result.scales,
            result.zeros,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            base_bits=self.bits,
        )
        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if not self._bias_enabled:
                raise ValueError(f"SlimLLMLinear `{self.name}`: received a bias but was built without one.")
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(f"SlimLLMLinear `{self.name}`: bias must have {self.out_features} entries.")
            source = bias.detach().to(dtype=torch.float64)
            stored_bias = source.to(dtype=torch.float32)
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError("SlimLLMLinear: bias must be finite.")
            if not torch.equal(stored_bias.to(torch.float64), source):
                raise ValueError("SlimLLMLinear: bias values cannot be stored exactly as float32.")
        if not hasattr(self, "slim_codes"):
            self._allocate_buffers(bias=self._bias_enabled)
        device = self.slim_bits.device
        self.slim_bits.data.copy_(result.group_bits.to(device=device, dtype=torch.uint8))
        self.slim_scales.data.copy_(result.scales.to(device=device, dtype=torch.float16))
        self.slim_zeros.data.copy_(result.zeros.to(device=device, dtype=torch.float16))
        codes = result.codes.to(device=device, dtype=torch.uint8)
        if tuple(codes.shape) != tuple(self.slim_codes.shape):
            self.slim_codes = codes.clone()
        else:
            self.slim_codes.data.copy_(codes)
        if stored_bias is not None:
            self.bias.data.copy_(stored_bias.to(device=device))
        elif self._bias_enabled:
            self.bias.data.zero_()
        self._packed_validated = True
        self.clear_weight_cache()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        self._packed_validated = False
        rules = slim_llm_tensor_rules(
            {
                "in_features": self.in_features,
                "out_features": self.out_features,
                "bits": self.bits,
                "group_size": self.group_size,
                "bias": getattr(self, "bias", None) is not None,
            }
        )
        for name, rule in rules.items():
            key = prefix + name
            incoming = state_dict.get(key)
            if isinstance(incoming, torch.Tensor) and not rule.accepts(tuple(incoming.shape), incoming.dtype):
                error_msgs.append(f"{key} has invalid SliM-LLM shape or dtype")
                return
        incoming = state_dict.get(prefix + "slim_codes")
        current = self._buffers.get("slim_codes")
        if isinstance(incoming, torch.Tensor) and current is not None and incoming.shape != current.shape:
            self._buffers["slim_codes"] = current.new_empty(incoming.shape)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _validate_loaded_state_layout(self) -> Optional[_SlimLLMLayout]:
        self._packed_validated = False
        if self.checkpoint_payload_is_meta():
            return None
        layout = _validate_slim_llm_tensors_layout(
            self.slim_codes,
            self.slim_bits,
            self.slim_scales,
            self.slim_zeros,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            base_bits=self.bits,
        )
        bias = getattr(self, "bias", None)
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"SlimLLMLinear `{getattr(self, 'name', '')}`: bias must have {self.out_features} entries."
                )
            if bias.dtype != torch.float32:
                raise ValueError(
                    f"SlimLLMLinear `{getattr(self, 'name', '')}`: bias must be float32, got {bias.dtype}."
                )
            if not bool(torch.isfinite(bias).all()):
                raise ValueError("SlimLLMLinear: bias must be finite.")
        self._packed_validated = True
        return layout

    def _validate_loaded_state(self) -> None:
        self._validate_loaded_state_layout()

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dtype = torch.float32 if dtype is None else dtype
        return decode_slim_llm_weight(
            self.slim_codes,
            self.slim_bits,
            self.slim_scales,
            self.slim_zeros,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            dtype=dtype,
            validate=False,
        )

    def effective_weight(self, dtype: Optional[torch.dtype | str] = None) -> torch.Tensor:
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        return self.dequantize_weight(dtype=dtype)

    def _decoded_rows(
        self,
        start: int,
        stop: int,
        *,
        layout: Optional[_SlimLLMLayout] = None,
    ) -> torch.Tensor:
        if layout is None:
            return decode_slim_llm_rows(
                self.slim_codes,
                self.slim_bits,
                self.slim_scales,
                self.slim_zeros,
                out_features=self.out_features,
                in_features=self.in_features,
                group_size=self.group_size,
                row_start=start,
                row_stop=stop,
                dtype=torch.float32,
                validate=False,
            )
        return _decode_slim_llm_rows_with_layout(
            self.slim_codes,
            self.slim_scales,
            self.slim_zeros,
            out_features=self.out_features,
            in_features=self.in_features,
            layout=layout,
            row_start=start,
            row_stop=stop,
            dtype=torch.float32,
        )

    def _linear_tile(
        self,
        x: torch.Tensor,
        start: int,
        stop: int,
        *,
        out: Optional[torch.Tensor] = None,
        layout: Optional[_SlimLLMLayout] = None,
    ) -> torch.Tensor:
        weight = self._decoded_rows(start, stop, layout=layout)
        if out is None:
            return torch.nn.functional.linear(x, weight)
        return torch.nn.functional.linear(x, weight, out=out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        empty = self.empty_linear_output(
            x,
            operands=(
                self._buffers.get("slim_scales"),
                self._buffers.get("slim_zeros"),
                self._buffers.get("bias"),
            ),
        )
        if empty is not None:
            return empty
        rows = self.input_rows(x)
        if x.shape[-1] != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__}({self.name}) expected input width {self.in_features}, got {x.shape[-1]}."
            )
        layout: Optional[_SlimLLMLayout] = None
        if not self._packed_validated:
            layout = self._validate_loaded_state_layout()
        dtype = x.dtype
        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        if layout is None:
            layout = _build_slim_llm_layout(self.in_features, self.group_size, self.slim_bits)
        with fp32_epilogue_context(x.device.type):
            bias = self.bias
            tracks_grad = torch.is_grad_enabled() and (
                x.requires_grad
                or self.slim_scales.requires_grad
                or self.slim_zeros.requires_grad
                or (bias is not None and bias.requires_grad)
            )
            if not tracks_grad and rows <= self.DECODE_ROW_LIMIT:
                # Decode batches keep the original full-width FP32 staging:
                # their batch is tiny, so the FP32 planes are small and the
                # single final cast avoids per-tile conversion launches.
                flat = x.reshape(rows, self.in_features).to(torch.float32)
                out = torch.empty((rows, self.out_features), dtype=torch.float32, device=x.device)
                for start in range(0, self.out_features, rows_per_tile):
                    stop = min(start + rows_per_tile, self.out_features)
                    weight = self._decoded_rows(start, stop, layout=layout)
                    tile = torch.nn.functional.linear(flat, weight)
                    out[:, start:stop].copy_(tile)
                    del weight, tile
                if bias is not None:
                    out.add_(bias)
                return out.reshape(*x.shape[:-1], self.out_features).to(dtype)
            if not tracks_grad:
                tile_values = (
                    self.PREFILL_TILE_VALUES if rows > self.PREFILL_TILE_SWITCH_ROWS else self.DECODE_TILE_VALUES
                )
                prefill_rows_per_tile = max(1, tile_values // max(1, self.in_features))
                out = torch.empty((rows, self.out_features), dtype=dtype, device=x.device)
                flat_rows = x.reshape(rows, self.in_features)
                chunk_rows = max(
                    1,
                    min(
                        self.ACTIVATION_CHUNK_VALUES // max(1, self.in_features),
                        self.ACTIVATION_CHUNK_VALUES // max(1, prefill_rows_per_tile),
                    ),
                )
                for start in range(0, self.out_features, prefill_rows_per_tile):
                    stop = min(start + prefill_rows_per_tile, self.out_features)
                    weight = self._decoded_rows(start, stop, layout=layout)
                    for row_start in range(0, rows, chunk_rows):
                        row_stop = min(row_start + chunk_rows, rows)
                        chunk = flat_rows[row_start:row_stop].to(torch.float32)
                        tile = torch.nn.functional.linear(chunk, weight)
                        if bias is not None:
                            tile.add_(bias[start:stop])
                        out[row_start:row_stop, start:stop].copy_(tile)
                        del chunk, tile
                    del weight
                return out.reshape(*x.shape[:-1], self.out_features)
            flat = x.reshape(rows, self.in_features).to(torch.float32)
            chunks = []
            for start in range(0, self.out_features, rows_per_tile):
                stop = min(start + rows_per_tile, self.out_features)
                tile = checkpoint(
                    self._linear_tile,
                    flat,
                    start,
                    stop,
                    layout=layout,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                chunks.append(tile)
            out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
            del chunks
            if bias is not None:
                out = out + bias
            return out.reshape(*x.shape[:-1], self.out_features).to(dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, "
            f"bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["SlimLLMLinear"]
