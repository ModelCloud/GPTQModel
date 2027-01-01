# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RPTQ linear layer for the ``rptq-cluster-v1`` packed layout.

Persistent state is packed signed weight codes in cluster-reordered column
order, per-output-row/per-cluster FP16 scales and INT16 zeros, the input
channel permutation, cluster boundaries, and optional static per-cluster
activation parameters. ``forward`` gathers the input channels, applies the
calibrated per-cluster activation fake-quant when enabled, and decodes weight
row tiles in FP32. No dense decoded weight is retained.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.rptq_codec import (
    SUPPORTED_ACTIVATION_BITS,
    SUPPORTED_BITS,
    _quantize_dequantize_activations_dynamic_fp32_inplace,
    balanced_bounds,
    packed_bytes,
    unpack_codes,
    validate_rptq_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import rptq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context
from ._runtime_cache import tensor_cache_key


_DECODE_CHUNK_VALUES = 1 << 20


class RPTQLinear(WeightOnlyQuantLinear):
    """RPTQ per-cluster affine linear (portable Torch decode)."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "rptq_codes",
        "rptq_scales",
        "rptq_zeros",
        "rptq_perm",
        "rptq_bounds",
        "rptq_act_scales",
        "rptq_act_zeros",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "rptq_codes",
        "rptq_scales",
        "rptq_zeros",
        "rptq_perm",
        "rptq_bounds",
        "rptq_act_scales",
        "rptq_act_zeros",
    )


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.RPTQ_TORCH,),
        methods=(METHOD.RPTQ,),
        formats={FORMAT.RPTQ: 100},
        bits=tuple(SUPPORTED_BITS),
        desc_act=(False,),
        sym=(False,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="RPTQ decodes cluster grids per tile inside forward.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "rptq"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    MODEL_DTYPE_BUFFERS = ()

    DECODE_TILE_VALUES = 1 << 20

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return rptq_tensor_rules(module_config)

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
        activation_bits: Optional[int] = None,
        clusters: Optional[int] = None,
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
            activation_bits=activation_bits,
            clusters=clusters,
        )

    @classmethod
    def _validate(
        cls,
        bits: int = 4,
        group_size: int = -1,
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
        activation_bits: Optional[int] = None,
        clusters: Optional[int] = None,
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
        if sym is not False:
            return False, NotImplementedError(
                f"{cls} only supports symmetric `[False]` quantization: actual sym = `{sym}`"
            )
        if group_size not in (-1, None):
            return False, NotImplementedError(
                f"{cls} only supports group_size `-1`: actual group_size = `{group_size}`"
            )
        if bits not in cls.CONSTRAINTS.bits:
            return False, NotImplementedError(
                f"{cls} only supports bits `{cls.CONSTRAINTS.bits}`: actual bits = `{bits}`"
            )
        if activation_bits is not None and activation_bits not in SUPPORTED_ACTIVATION_BITS:
            return False, NotImplementedError(
                f"{cls} only supports activation_bits `{SUPPORTED_ACTIVATION_BITS}`: "
                f"actual activation_bits = `{activation_bits}`"
            )
        if clusters is not None and (isinstance(clusters, bool) or not isinstance(clusters, int) or clusters <= 0):
            return False, ValueError(f"{cls}: `clusters` must be a positive integer, got {clusters!r}.")
        if clusters is not None and in_features is not None and clusters > in_features:
            return False, ValueError(f"{cls}: `clusters` ({clusters}) cannot exceed in_features ({in_features}).")
        return True, None

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = False,
        format: FORMAT = FORMAT.RPTQ,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.RPTQ_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
        activation_bits: int = 4,
        activation_dynamic: bool = True,
        clusters: int = 32,
        **kwargs,
    ):
        del lm_head_name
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
            group_size=group_size,
            desc_act=bool(desc_act),
            sym=bool(sym),
            in_features=int(in_features),
            out_features=int(out_features),
            pack_dtype=pack_dtype,
            dtype=dtype,
            adapter=adapter,
            activation_bits=activation_bits,
            clusters=clusters,
        )
        if err is not None:
            raise err
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = int(group_size)
        # RPTQ replaces fixed groups with input-channel clusters; preserve the
        # requested sentinel so checkpoint reconstruction matches the config.
        self.group_size = self.requested_group_size
        self.desc_act = bool(desc_act)
        self.sym = bool(sym)
        self.activation_bits = int(activation_bits)
        if not isinstance(activation_dynamic, bool):
            raise TypeError(
                f"RPTQLinear: `activation_dynamic` must be a bool, got "
                f"{type(activation_dynamic).__name__} ({activation_dynamic!r})."
            )
        self.activation_dynamic = activation_dynamic
        self.clusters = int(clusters)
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
        with torch.inference_mode(False):
            self.register_buffer(
                "rptq_codes",
                torch.zeros(
                    (rows, packed_bytes(columns, self.bits)),
                    dtype=torch.uint8,
                    device=device,
                ),
            )
            self.register_buffer(
                "rptq_scales",
                torch.ones((rows, self.clusters), dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "rptq_zeros",
                torch.zeros((rows, self.clusters), dtype=torch.int16, device=device),
            )
            self.register_buffer(
                "rptq_perm",
                torch.arange(columns, dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "rptq_bounds",
                balanced_bounds(columns, self.clusters, device=device),
            )
            self.register_buffer(
                "rptq_act_scales",
                torch.ones(self.clusters, dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "rptq_act_zeros",
                torch.zeros(self.clusters, dtype=torch.int16, device=device),
            )
            if bias:
                self.register_buffer("bias", torch.zeros(rows, dtype=torch.float32, device=device))
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """RPTQ keeps no decoded weight cache; drop cluster metadata."""

        self._cluster_cache = None

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_cluster_cache", None)
        return state

    def pack(self, linear: nn.Module = None, *, rptq_result=None, **kwargs):
        """Copy an ``RPTQQuantResult`` payload into the persistent buffers."""

        del kwargs
        if rptq_result is None:
            raise ValueError("RPTQLinear.pack requires an `rptq_result` from the RPTQ quantizer.")
        if int(rptq_result.bits) != int(self.bits):
            raise ValueError(
                f"RPTQLinear `{self.name}`: built for {self.bits}-bit codes but the result is {rptq_result.bits}-bit."
            )
        if int(rptq_result.activation_bits) != int(self.activation_bits):
            raise ValueError(
                f"RPTQLinear `{self.name}`: built for activation_bits={self.activation_bits} "
                f"but the result has {rptq_result.activation_bits}."
            )
        if self.activation_bits < 16 and rptq_result.activation_dynamic != self.activation_dynamic:
            raise ValueError(
                f"RPTQLinear `{self.name}`: built for activation_dynamic={self.activation_dynamic} "
                f"but the result has {rptq_result.activation_dynamic}."
            )
        if int(rptq_result.in_features) != self.in_features:
            raise ValueError(
                f"RPTQLinear `{self.name}`: in_features {self.in_features} != result {rptq_result.in_features}."
            )
        if int(rptq_result.out_features) != self.out_features:
            raise ValueError(
                f"RPTQLinear `{self.name}`: out_features {self.out_features} != result {rptq_result.out_features}."
            )
        if int(rptq_result.clusters) != self.clusters:
            raise ValueError(f"RPTQLinear `{self.name}`: clusters {self.clusters} != result {rptq_result.clusters}.")
        validate_rptq_tensors(
            rptq_result.codes,
            rptq_result.scales,
            rptq_result.zeros,
            rptq_result.perm,
            rptq_result.bounds,
            rptq_result.act_scales,
            rptq_result.act_zeros,
            in_features=self.in_features,
            out_features=self.out_features,
            clusters=self.clusters,
            bits=self.bits,
            activation_bits=self.activation_bits,
        )
        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(f"RPTQLinear `{self.name}`: bias must have {self.out_features} entries.")
            if hasattr(self, "rptq_codes") and self.bias is None:
                raise ValueError(f"RPTQLinear `{self.name}`: received a bias but was built without one.")
            source = bias.detach().to(dtype=torch.float64)
            stored_bias = source.to(dtype=torch.float32)
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError(f"RPTQLinear `{self.name}`: bias must be finite.")
            if not torch.equal(stored_bias.to(torch.float64), source):
                raise ValueError(f"RPTQLinear `{self.name}`: bias values cannot be stored exactly as float32.")
        if not hasattr(self, "rptq_codes"):
            self._allocate_buffers(bias=bias is not None)
        self._packed_validated = False
        # Copy directly into the destination buffers so cross-device pack does
        # not stage a second full payload copy on the target device.
        self.rptq_codes.data.copy_(rptq_result.codes)
        self.rptq_scales.data.copy_(rptq_result.scales)
        self.rptq_zeros.data.copy_(rptq_result.zeros)
        self.rptq_perm.data.copy_(rptq_result.perm)
        self.rptq_bounds.data.copy_(rptq_result.bounds)
        self.rptq_act_scales.data.copy_(rptq_result.act_scales)
        self.rptq_act_zeros.data.copy_(rptq_result.act_zeros)
        if stored_bias is not None:
            self.bias.data.copy_(stored_bias)
        self._packed_validated = True
        self.clear_weight_cache()

    def _load_from_state_dict(self, *args, **kwargs):
        self._packed_validated = False
        self.clear_weight_cache()
        super()._load_from_state_dict(*args, **kwargs)

    def _validate_loaded_state(self) -> None:
        self._packed_validated = False
        self.clear_weight_cache()
        if self.checkpoint_payload_is_meta():
            return
        validate_rptq_tensors(
            self.rptq_codes,
            self.rptq_scales,
            self.rptq_zeros,
            self.rptq_perm,
            self.rptq_bounds,
            self.rptq_act_scales,
            self.rptq_act_zeros,
            in_features=self.in_features,
            out_features=self.out_features,
            clusters=self.clusters,
            bits=self.bits,
            activation_bits=self.activation_bits,
        )
        bias = getattr(self, "bias", None)
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(f"RPTQLinear `{self.name}`: bias must have {self.out_features} entries.")
            if bias.dtype != torch.float32:
                raise ValueError(f"RPTQLinear `{self.name}`: bias must be float32, got {bias.dtype}.")
            if not bool(torch.isfinite(bias).all()):
                raise ValueError(f"RPTQLinear `{self.name}`: bias must be finite.")
        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    def _cluster_metadata(self) -> tuple[list[int], torch.Tensor]:
        bounds = self.rptq_bounds
        key = tensor_cache_key(bounds)
        device = bounds.device
        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        cached = getattr(self, "_cluster_cache", None)
        if cached is not None and cached[0] == key:
            if cached[1] == stream:
                return cached[2], cached[3]
            bounds_list = cached[2]
        else:
            bounds_list = bounds.tolist()
        sizes = (bounds[1:] - bounds[:-1]).to(dtype=torch.int64)
        columns = torch.repeat_interleave(
            torch.arange(self.clusters, dtype=torch.int64, device=device),
            sizes,
            output_size=self.in_features,
        )
        # Host bounds can be shared, but device indices belong to the stream
        # that enqueued their construction.
        self._cluster_cache = (key, stream, bounds_list, columns)
        return bounds_list, columns

    def _decoded_rows(
        self,
        start: int,
        stop: int,
        cluster_columns: torch.Tensor,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        rows = stop - start
        decoded = torch.empty((rows, self.in_features), dtype=dtype, device=self.rptq_codes.device)
        rows_per_chunk = max(1, min(rows, _DECODE_CHUNK_VALUES // max(1, self.in_features)))
        for offset in range(0, rows, rows_per_chunk):
            chunk_stop = min(offset + rows_per_chunk, rows)
            chunk_rows = chunk_stop - offset
            signed = unpack_codes(
                self.rptq_codes[start + offset : start + chunk_stop],
                chunk_rows,
                self.in_features,
                self.bits,
                check_padding=False,
            )
            scales = self.rptq_scales[start + offset : start + chunk_stop].to(device=signed.device, dtype=dtype)
            zeros = self.rptq_zeros[start + offset : start + chunk_stop].to(device=signed.device, dtype=dtype)
            decoded_chunk = decoded[offset:chunk_stop]
            decoded_chunk.copy_(signed)
            del signed
            # Reuse one broadcast plane at a time instead of holding both
            # full-tile zero and scale column planes together.
            zero_cols = zeros[:, cluster_columns]
            decoded_chunk.sub_(zero_cols)
            del zero_cols
            scale_cols = scales[:, cluster_columns]
            decoded_chunk.mul_(scale_cols)
            del scale_cols
        return decoded

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode the full projection into original input-column order."""

        dtype = torch.float32 if dtype is None else dtype
        self._validate_loaded_state()
        device = self.rptq_codes.device
        _, cluster_columns = self._cluster_metadata()
        perm = self.rptq_perm.to(device=device, dtype=torch.int64)
        original = torch.empty((self.out_features, self.in_features), dtype=dtype, device=device)
        rows_per_chunk = max(1, _DECODE_CHUNK_VALUES // max(1, self.in_features))
        for start in range(0, self.out_features, rows_per_chunk):
            stop = min(start + rows_per_chunk, self.out_features)
            decoded = self._decoded_rows(start, stop, cluster_columns, dtype=torch.float64)
            original[start:stop, perm] = decoded.to(dtype)
        return original

    def _apply_activation_quant(
        self,
        values: torch.Tensor,
        *,
        bounds_list: Optional[list[int]] = None,
    ) -> torch.Tensor:
        if self.activation_bits == 16:
            return values
        if bounds_list is None:
            bounds_list = self._cluster_metadata()[0]
        if self.activation_dynamic:
            return _quantize_dequantize_activations_dynamic_fp32_inplace(
                values,
                self.rptq_bounds,
                self.activation_bits,
                bounds_list=bounds_list,
            )
        device = values.device
        scales = self.rptq_act_scales.to(device=device, dtype=torch.float32)
        zeros = self.rptq_act_zeros.to(device=device, dtype=torch.float32)
        for index in range(self.clusters):
            start = bounds_list[index]
            stop = bounds_list[index + 1]
            segment = values[:, start:stop]
            codes = segment / scales[index]
            codes.round_()
            codes.add_(zeros[index])
            codes.clamp_(
                min=-(1 << (self.activation_bits - 1)),
                max=(1 << (self.activation_bits - 1)) - 1,
            )
            codes.sub_(zeros[index])
            codes.mul_(scales[index])
            segment.copy_(codes)
        return values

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
        perm = self.rptq_perm.to(device=flat.device, dtype=torch.int64)
        flat = flat.index_select(1, perm)
        if flat.dtype != torch.float32:
            flat = flat.to(torch.float32)
        bounds_list, cluster_columns = self._cluster_metadata()
        flat = self._apply_activation_quant(flat, bounds_list=bounds_list)

        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        if self.out_features <= rows_per_tile:
            with fp32_epilogue_context(x.device.type):
                weight = self._decoded_rows(0, self.out_features, cluster_columns)
                out = torch.nn.functional.linear(flat, weight)
                if self.bias is not None:
                    out = out + self.bias
                del weight
            del flat
            return out.reshape(*x.shape[:-1], self.out_features).to(dtype)
        out = torch.empty((rows, self.out_features), dtype=dtype, device=x.device)
        with fp32_epilogue_context(x.device.type):
            for start in range(0, self.out_features, rows_per_tile):
                stop = min(start + rows_per_tile, self.out_features)
                weight = self._decoded_rows(start, stop, cluster_columns)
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
            f"bits={self.bits}, activation_bits={self.activation_bits}, "
            f"activation_dynamic={self.activation_dynamic}, clusters={self.clusters}, "
            f"bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["RPTQLinear"]
