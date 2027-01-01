# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SpQR linear layer for the ``spqr-v1`` two-level sparse layout.

The module retains only packed 3-bit codes, 3-bit second-level code pairs,
FP16 second-level affine parameters, and the CSR outlier table.  Forward
decodes one bounded output-row tile at a time and releases it after the
projection, so no dense decoded weight is retained across calls.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.spqr_codec import (
    SPQR_BITS,
    SPQR_GROUP_SIZE,
    SPQR_LAYOUT_VERSION,
    SPQR_ROW_GROUP_SIZE,
    decode_spqr_rows,
    decode_spqr_weight,
    packed_bytes,
    spqr_group_count,
    spqr_row_group_count,
    validate_spqr_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import spqr_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


class SpQRLinear(WeightOnlyQuantLinear):
    """SpQR two-level affine plus sparse-outlier linear (portable Torch)."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "spqr_qweight",
        "spqr_group_codes",
        "spqr_ss",
        "spqr_zs",
        "spqr_sz",
        "spqr_zz",
        "spqr_rows",
        "spqr_cols",
        "spqr_vals",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "spqr_qweight",
        "spqr_group_codes",
        "spqr_ss",
        "spqr_zs",
        "spqr_sz",
        "spqr_zz",
        "spqr_rows",
        "spqr_cols",
        "spqr_vals",
    )
    CHECKPOINT_OPTIONAL_EMPTY_BUFFERS = (
        "spqr_cols",
        "spqr_vals",
    )
    VARIABLE_SHAPE_BUFFERS = (
        "spqr_cols",
        "spqr_vals",
    )


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.SPQR_TORCH,),
        methods=(METHOD.SPQR,),
        formats={FORMAT.SPQR: 100},
        bits=(SPQR_BITS,),
        desc_act=(False,),
        sym=(False,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="SpQR decodes two-level packed tiles and sparse CSR entries inside forward.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "spqr"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    MODEL_DTYPE_BUFFERS = ()

    DECODE_TILE_VALUES = 1 << 20
    FORWARD_ROW_VALUES = 1 << 23
    FORWARD_FP32_OUTPUT_VALUES = 1 << 20
    FORWARD_OUTPUT_TILE_VALUES = 1 << 23

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return spqr_tensor_rules(module_config)

    @classmethod
    def validate(
        cls,
        bits: int,
        group_size: int = SPQR_GROUP_SIZE,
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
        row_group_size: Optional[int] = SPQR_ROW_GROUP_SIZE,
        layout_version: Optional[str] = SPQR_LAYOUT_VERSION,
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
            row_group_size=row_group_size,
            layout_version=layout_version,
        )

    @classmethod
    def _validate(
        cls,
        bits: int = SPQR_BITS,
        group_size: int = SPQR_GROUP_SIZE,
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
        row_group_size: Optional[int] = SPQR_ROW_GROUP_SIZE,
        layout_version: Optional[str] = SPQR_LAYOUT_VERSION,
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
        if bits != SPQR_BITS:
            return False, NotImplementedError(
                f"{cls} only supports bits {SPQR_BITS}: actual bits = `{bits}`"
            )
        if isinstance(group_size, bool) or group_size != SPQR_GROUP_SIZE:
            return False, NotImplementedError(
                f"{cls} only supports group_size {SPQR_GROUP_SIZE}: actual = `{group_size}`"
            )
        if desc_act not in (False, None):
            return False, NotImplementedError(
                f"{cls} only supports desc_act `[False]`: actual desc_act = `{desc_act}`"
            )
        if sym is not False:
            return False, NotImplementedError(
                f"{cls} only supports asymmetric grids (`sym=False`): actual sym = `{sym}`"
            )
        if row_group_size is None:
            return False, NotImplementedError(
                f"{cls} requires row_group_size={SPQR_ROW_GROUP_SIZE}."
            )
        if isinstance(row_group_size, bool) or row_group_size != SPQR_ROW_GROUP_SIZE:
            return False, NotImplementedError(
                f"{cls} only supports row_group_size {SPQR_ROW_GROUP_SIZE}: actual = `{row_group_size}`"
            )
        if layout_version is None or layout_version != SPQR_LAYOUT_VERSION:
            return False, NotImplementedError(
                f"{cls} only supports layout_version `{SPQR_LAYOUT_VERSION}`: actual = `{layout_version}`"
            )
        return True, None

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = SPQR_GROUP_SIZE,
        desc_act: bool = False,
        sym: bool = False,
        format: FORMAT = FORMAT.SPQR,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.SPQR_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
        row_group_size: int = SPQR_ROW_GROUP_SIZE,
        layout_version: str = SPQR_LAYOUT_VERSION,
        **kwargs,
    ):
        del lm_head_name
        if row_group_size is None or layout_version is None:
            raise ValueError(
                "SpQRLinear requires explicit row_group_size and layout_version."
            )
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
            desc_act=desc_act,
            sym=sym,
            in_features=in_features,
            out_features=out_features,
            pack_dtype=pack_dtype,
            dtype=dtype,
            adapter=adapter,
            row_group_size=row_group_size,
            layout_version=layout_version,
        )
        if err is not None:
            raise err
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"SpQRLinear: in_features and out_features must be positive, "
                f"got in_features={in_features}, out_features={out_features}."
            )
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = int(group_size)
        self.group_size = int(group_size)
        self.row_group_size = int(row_group_size)
        self.desc_act = False
        self.sym = False
        self.layout_version = layout_version
        self._bias_enabled = bool(bias)
        self._packed_validated = False
        if register_buffers:
            self._allocate_buffers(bias=bias)
        elif not bias:
            self.bias = None

    def _allocate_buffers(self, *, bias: bool) -> None:
        n, k = self.out_features, self.in_features
        device = getattr(self, "device", None)
        if not isinstance(device, (torch.device, str)):
            device = torch.get_default_device()
        groups = spqr_group_count(k, self.group_size)
        row_groups = spqr_row_group_count(n, self.row_group_size)
        with torch.inference_mode(False):
            self.register_buffer(
                "spqr_qweight",
                torch.zeros(
                    (n, packed_bytes(k, SPQR_BITS)), dtype=torch.uint8, device=device
                ),
            )
            self.register_buffer(
                "spqr_group_codes",
                torch.zeros(
                    (n, packed_bytes(2 * groups, SPQR_BITS)),
                    dtype=torch.uint8,
                    device=device,
                ),
            )
            for name in ("spqr_ss", "spqr_zs", "spqr_sz", "spqr_zz"):
                self.register_buffer(
                    name,
                    torch.ones((row_groups, groups), dtype=torch.float16, device=device),
                )
            self.spqr_zs.zero_()
            self.spqr_zz.zero_()
            self.register_buffer(
                "spqr_rows",
                torch.zeros((n + 1,), dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "spqr_cols",
                torch.empty((0,), dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "spqr_vals",
                torch.empty((0,), dtype=torch.float16, device=device),
            )
            if bias:
                self.register_buffer(
                    "bias", torch.zeros(n, dtype=torch.float32, device=device)
                )
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """SpQR retains only packed buffers and sparse metadata."""

    def pack(self, linear: nn.Module = None, *, spqr_result=None, **kwargs):
        del kwargs
        if spqr_result is None:
            raise ValueError(
                "SpQRLinear.pack requires a `spqr_result` from the SpQR quantizer."
            )
        result = spqr_result
        if int(result.bits) != int(self.bits):
            raise ValueError(
                f"SpQRLinear `{self.name}`: built for {self.bits}-bit codes but result is {result.bits}."
            )
        if int(result.in_features) != self.in_features:
            raise ValueError(
                f"SpQRLinear `{self.name}`: in_features {self.in_features} != result {result.in_features}."
            )
        if int(result.out_features) != self.out_features:
            raise ValueError(
                f"SpQRLinear `{self.name}`: out_features {self.out_features} != result {result.out_features}."
            )
        if int(result.group_size) != self.group_size:
            raise ValueError(
                f"SpQRLinear `{self.name}`: group_size {self.group_size} != result {result.group_size}."
            )
        if int(result.row_group_size) != self.row_group_size:
            raise ValueError(
                f"SpQRLinear `{self.name}`: row_group_size {self.row_group_size} != result {result.row_group_size}."
            )
        if result.layout_version != self.layout_version:
            raise ValueError(
                f"SpQRLinear `{self.name}`: layout_version {self.layout_version!r} != result {result.layout_version!r}."
            )
        validate_spqr_tensors(
            result.qweight,
            result.group_codes,
            result.ss,
            result.zs,
            result.sz,
            result.zz,
            result.rows,
            result.cols,
            result.vals,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            row_group_size=self.row_group_size,
        )
        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if not self._bias_enabled:
                raise ValueError(
                    f"SpQRLinear `{self.name}`: received a bias but was built without one."
                )
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"SpQRLinear `{getattr(self, 'name', '')}`: bias must have {self.out_features} entries."
                )
            source = bias.detach().to(dtype=torch.float64)
            stored_bias = source.to(dtype=torch.float32)
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError("SpQRLinear: bias must be finite.")
            if not torch.equal(stored_bias.to(torch.float64), source):
                raise ValueError("SpQRLinear: bias values cannot be stored exactly as float32.")
        if not hasattr(self, "spqr_qweight"):
            self._allocate_buffers(bias=self._bias_enabled)
        device = self.spqr_qweight.device
        self.spqr_qweight.data.copy_(result.qweight.to(device=device))
        self.spqr_group_codes.data.copy_(result.group_codes.to(device=device))
        for name, value in (
            ("spqr_ss", result.ss),
            ("spqr_zs", result.zs),
            ("spqr_sz", result.sz),
            ("spqr_zz", result.zz),
        ):
            getattr(self, name).data.copy_(value.to(device=device, dtype=torch.float16))
        self.spqr_rows.data.copy_(result.rows.to(device=device, dtype=torch.int32))
        cols = result.cols.to(device=device, dtype=torch.int32)
        vals = result.vals.to(device=device, dtype=torch.float16)
        if tuple(cols.shape) != tuple(self.spqr_cols.shape):
            self.spqr_cols = cols.clone()
        else:
            self.spqr_cols.data.copy_(cols)
        if tuple(vals.shape) != tuple(self.spqr_vals.shape):
            self.spqr_vals = vals.clone()
        else:
            self.spqr_vals.data.copy_(vals)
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
        rules = spqr_tensor_rules(
            {
                "in_features": self.in_features,
                "out_features": self.out_features,
                "bits": self.bits,
                "group_size": self.group_size,
                "row_group_size": self.row_group_size,
                "bias": getattr(self, "bias", None) is not None,
            }
        )
        # Check all supplied tensors before resizing either CSR buffer or
        # letting PyTorch implicitly cast packed data during copy_.
        for name, rule in rules.items():
            key = prefix + name
            incoming = state_dict.get(key)
            if isinstance(incoming, torch.Tensor) and not rule.accepts(tuple(incoming.shape), incoming.dtype):
                error_msgs.append(f"{key} has invalid SpQR shape or dtype")
                return
        for name in self.VARIABLE_SHAPE_BUFFERS:
            incoming = state_dict.get(prefix + name)
            current = self._buffers.get(name)
            if isinstance(incoming, torch.Tensor) and current is not None and incoming.shape != current.shape:
                self._buffers[name] = current.new_empty(incoming.shape)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _validate_loaded_state(self) -> None:
        self._packed_validated = False
        if self.checkpoint_payload_is_meta():
            return
        validate_spqr_tensors(
            self.spqr_qweight,
            self.spqr_group_codes,
            self.spqr_ss,
            self.spqr_zs,
            self.spqr_sz,
            self.spqr_zz,
            self.spqr_rows,
            self.spqr_cols,
            self.spqr_vals,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            row_group_size=self.row_group_size,
        )
        bias = getattr(self, "bias", None)
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"SpQRLinear `{getattr(self, 'name', '')}`: bias must have {self.out_features} entries."
                )
            if bias.dtype != torch.float32:
                raise ValueError(
                    f"SpQRLinear `{getattr(self, 'name', '')}`: bias must be float32, got {bias.dtype}."
                )
            if not bool(torch.isfinite(bias).all()):
                raise ValueError("SpQRLinear: bias must be finite.")
        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dtype = torch.float32 if dtype is None else dtype
        return decode_spqr_weight(
            self.spqr_qweight,
            self.spqr_group_codes,
            self.spqr_ss,
            self.spqr_zs,
            self.spqr_sz,
            self.spqr_zz,
            self.spqr_rows,
            self.spqr_cols,
            self.spqr_vals,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            row_group_size=self.row_group_size,
            dtype=dtype,
            validate=False,
        )

    def effective_weight(self, dtype: Optional[torch.dtype | str] = None) -> torch.Tensor:
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        return self.dequantize_weight(dtype=dtype)

    def _decoded_rows(self, start: int, stop: int) -> torch.Tensor:
        return decode_spqr_rows(
            self.spqr_qweight,
            self.spqr_group_codes,
            self.spqr_ss,
            self.spqr_zs,
            self.spqr_sz,
            self.spqr_zz,
            self.spqr_rows,
            self.spqr_cols,
            self.spqr_vals,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            row_group_size=self.row_group_size,
            row_start=start,
            row_stop=stop,
            dtype=torch.float32,
            validate=False,
        )

    def _linear_tile(
        self, x: torch.Tensor, start: int, stop: int, *, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weight = self._decoded_rows(start, stop)
        if out is None:
            return torch.nn.functional.linear(x, weight)
        return torch.nn.functional.linear(x, weight, out=out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        empty = self.empty_linear_output(
            x, operands=(self.bias, self.spqr_ss, self.spqr_zs, self.spqr_sz, self.spqr_zz, self.spqr_vals),
        )
        if empty is not None:
            return empty
        rows = self.input_rows(x)
        if x.shape[-1] != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__}({self.name}) expected input width "
                f"{self.in_features}, got {x.shape[-1]}."
            )
        if not self._packed_validated:
            self._validate_loaded_state()
        dtype = x.dtype
        rows_per_chunk = max(1, self.FORWARD_ROW_VALUES // max(1, self.in_features))
        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        with fp32_epilogue_context(x.device.type):
            flat_x = x.reshape(rows, self.in_features)
            bias = self.bias
            tracks_grad = torch.is_grad_enabled() and (
                flat_x.requires_grad
                or self.spqr_qweight.requires_grad
                or self.spqr_group_codes.requires_grad
                or self.spqr_ss.requires_grad
                or self.spqr_zs.requires_grad
                or self.spqr_sz.requires_grad
                or self.spqr_zz.requires_grad
                or self.spqr_rows.requires_grad
                or self.spqr_cols.requires_grad
                or self.spqr_vals.requires_grad
                or (bias is not None and bias.requires_grad)
            )
            if not tracks_grad:
                if rows * self.out_features <= self.FORWARD_FP32_OUTPUT_VALUES:
                    flat = flat_x.to(torch.float32)
                    out = torch.empty(
                        (rows, self.out_features), dtype=torch.float32, device=x.device
                    )
                    for start in range(0, self.out_features, rows_per_tile):
                        stop = min(start + rows_per_tile, self.out_features)
                        weight = self._decoded_rows(start, stop)
                        tile = torch.nn.functional.linear(flat, weight)
                        out[:, start:stop].copy_(tile)
                        del weight, tile
                    if bias is not None:
                        out.add_(bias)
                    return out.reshape(*x.shape[:-1], self.out_features).to(dtype)
                out = torch.empty(
                    (rows, self.out_features), dtype=dtype, device=x.device
                )
                if rows <= rows_per_chunk:
                    flat = flat_x.to(torch.float32)
                    for start in range(0, self.out_features, rows_per_tile):
                        stop = min(start + rows_per_tile, self.out_features)
                        weight = self._decoded_rows(start, stop)
                        bias_tile = None if bias is None else bias[start:stop]
                        tile_rows = max(1, stop - start)
                        linear_rows = max(
                            1, self.FORWARD_OUTPUT_TILE_VALUES // tile_rows
                        )
                        for row_start in range(0, rows, linear_rows):
                            row_stop = min(row_start + linear_rows, rows)
                            tile = torch.nn.functional.linear(
                                flat[row_start:row_stop], weight
                            )
                            if bias_tile is not None:
                                tile.add_(bias_tile)
                            out[row_start:row_stop, start:stop].copy_(tile)
                            del tile
                        del weight, bias_tile
                    del flat
                else:
                    for start in range(0, self.out_features, rows_per_tile):
                        stop = min(start + rows_per_tile, self.out_features)
                        weight = self._decoded_rows(start, stop)
                        bias_tile = None if bias is None else bias[start:stop]
                        tile_rows = max(1, stop - start)
                        linear_rows = max(
                            1, self.FORWARD_OUTPUT_TILE_VALUES // tile_rows
                        )
                        for row_start in range(0, rows, rows_per_chunk):
                            row_stop = min(row_start + rows_per_chunk, rows)
                            flat = flat_x[row_start:row_stop].to(torch.float32)
                            for sub_start in range(
                                row_start, row_stop, linear_rows
                            ):
                                sub_stop = min(
                                    sub_start + linear_rows, row_stop
                                )
                                local_start = sub_start - row_start
                                local_stop = sub_stop - row_start
                                tile = torch.nn.functional.linear(
                                    flat[local_start:local_stop], weight
                                )
                                if bias_tile is not None:
                                    tile.add_(bias_tile)
                                out[sub_start:sub_stop, start:stop].copy_(tile)
                                del tile
                            del flat
                        del weight
                return out.reshape(*x.shape[:-1], self.out_features)
            flat = flat_x.to(torch.float32)
            chunks = []
            for start in range(0, self.out_features, rows_per_tile):
                stop = min(start + rows_per_tile, self.out_features)
                tile = checkpoint(
                    self._linear_tile,
                    flat,
                    start,
                    stop,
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
            f"row_group_size={self.row_group_size}, "
            f"bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["SpQRLinear"]
