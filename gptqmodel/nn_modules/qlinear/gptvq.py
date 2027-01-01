# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTVQ linear layer for the ``gptvq-d2-v1`` packed layout.

The module stores 4-bit codebook indices, INT8 2D codebooks and one FP32
codebook scale per 8x256 weight group.  It never retains a dense decoded
weight: ``forward`` decodes bounded output-row tiles in FP32, runs the
reduction in FP32 and adds the canonical FP32 bias once before casting back
to the activation dtype.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.gptvq_codec import (
    GPTVQ_CODEBOOK_SIZE,
    GPTVQ_GROUP_BYTES,
    GPTVQ_GROUP_COLUMNS,
    GPTVQ_GROUP_ROWS,
    GPTVQ_GROUP_SIZE,
    GPTVQ_INDEX_BITS,
    GPTVQ_LAYOUT_VERSION,
    GPTVQ_VECTOR_SIZE,
    _decode_gptvq_groups,
    decode_gptvq_weight,
    gptvq_group_count,
    validate_gptvq_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import gptvq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


class GPTVQLinear(WeightOnlyQuantLinear):
    """GPTVQ 2D codebook linear (portable Torch decode)."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "gptvq_indices",
        "gptvq_codebook",
        "gptvq_codebook_scale",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "gptvq_indices",
        "gptvq_codebook",
        "gptvq_codebook_scale",
    )


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.GPTVQ_TORCH,),
        methods=(METHOD.GPTVQ,),
        formats={FORMAT.GPTVQ: 100},
        bits=(2,),
        desc_act=(False,),
        sym=(True,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="GPTVQ decodes codebook tiles inside forward.",
        in_features_divisible_by=(GPTVQ_GROUP_COLUMNS,),
        out_features_divisible_by=(GPTVQ_GROUP_ROWS,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "gptvq"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    # Keep the canonical linear bias in FP32 across dtype moves; the module
    # adds it in the wide accumulator exactly once.
    MODEL_DTYPE_BUFFERS = ()

    # At most 2^20 FP32 values of decoded weight per tile.
    DECODE_TILE_VALUES = 1 << 20
    # Bound the FP32 activation widening to an 8 MiB row chunk. Low-precision
    # prefill batches split into at most eight chunks so small decode calls
    # keep the original single GEMM.
    ACTIVATION_CHUNK_BYTES = 8 << 20
    ACTIVATION_MAX_CHUNKS = 8

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return gptvq_tensor_rules(module_config)

    @classmethod
    def validate(
        cls,
        bits: int,
        group_size: int = GPTVQ_GROUP_SIZE,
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
        vector_size: Optional[int] = GPTVQ_VECTOR_SIZE,
        index_bits: Optional[int] = GPTVQ_INDEX_BITS,
        group_columns: Optional[int] = GPTVQ_GROUP_COLUMNS,
        group_rows: Optional[int] = GPTVQ_GROUP_ROWS,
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
            vector_size=vector_size,
            index_bits=index_bits,
            group_columns=group_columns,
            group_rows=group_rows,
        )

    @classmethod
    def _validate(
        cls,
        bits: int = 2,
        group_size: int = GPTVQ_GROUP_SIZE,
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
        vector_size: Optional[int] = GPTVQ_VECTOR_SIZE,
        index_bits: Optional[int] = GPTVQ_INDEX_BITS,
        group_columns: Optional[int] = GPTVQ_GROUP_COLUMNS,
        group_rows: Optional[int] = GPTVQ_GROUP_ROWS,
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
        if desc_act is not False and desc_act is not None:
            return False, NotImplementedError(
                f"{cls} only supports desc_act `[False]`: actual desc_act = `{desc_act}`"
            )
        if not isinstance(sym, bool) or not sym:
            return False, NotImplementedError(
                f"{cls} only supports symmetric `[True]` quantization: actual sym = `{sym}`"
            )
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size != GPTVQ_GROUP_SIZE:
            return False, NotImplementedError(
                f"{cls} only supports group_size `{GPTVQ_GROUP_SIZE}`: actual group_size = `{group_size}`"
            )
        if vector_size is None:
            vector_size = GPTVQ_VECTOR_SIZE
        if index_bits is None:
            index_bits = GPTVQ_INDEX_BITS
        if group_columns is None:
            group_columns = GPTVQ_GROUP_COLUMNS
        if group_rows is None:
            group_rows = GPTVQ_GROUP_ROWS
        for name, actual, expected in (
            ("vector_size", vector_size, GPTVQ_VECTOR_SIZE),
            ("index_bits", index_bits, GPTVQ_INDEX_BITS),
            ("group_columns", group_columns, GPTVQ_GROUP_COLUMNS),
            ("group_rows", group_rows, GPTVQ_GROUP_ROWS),
        ):
            if isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
                return False, NotImplementedError(
                    f"{cls} only supports {name} `{expected}`: actual {name} = `{actual}`"
                )
        if group_rows * group_columns != group_size:
            return False, NotImplementedError(
                f"{cls} requires group_rows * group_columns == group_size "
                f"({group_rows} * {group_columns} != {group_size})"
            )
        return True, None

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = GPTVQ_GROUP_SIZE,
        desc_act: bool = False,
        sym: bool = True,
        format: FORMAT = FORMAT.GPTVQ,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.GPTVQ_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
        vector_size: int = GPTVQ_VECTOR_SIZE,
        index_bits: int = GPTVQ_INDEX_BITS,
        group_columns: int = GPTVQ_GROUP_COLUMNS,
        group_rows: int = GPTVQ_GROUP_ROWS,
        **kwargs,
    ):
        del lm_head_name
        requested_group_size = int(group_size)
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
            group_size=requested_group_size,
            desc_act=desc_act,
            sym=sym,
            in_features=in_features,
            out_features=out_features,
            pack_dtype=pack_dtype,
            dtype=dtype,
            adapter=adapter,
            vector_size=vector_size,
            index_bits=index_bits,
            group_columns=group_columns,
            group_rows=group_rows,
        )
        if err is not None:
            raise err
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"GPTVQLinear: in_features and out_features must be positive, "
                f"got in_features={in_features}, out_features={out_features}."
            )
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = requested_group_size
        self.group_size = requested_group_size
        self.desc_act = bool(desc_act)
        self.sym = bool(sym)
        self.vector_size = int(vector_size)
        self.index_bits = int(index_bits)
        self.group_columns = int(group_columns)
        self.group_rows = int(group_rows)
        self._bias_enabled = bool(bias)
        self.layout_version = GPTVQ_LAYOUT_VERSION
        try:
            groups = gptvq_group_count(
                self.out_features,
                self.in_features,
                group_rows=self.group_rows,
                group_columns=self.group_columns,
            )
        except ValueError as exc:
            raise ValueError(f"GPTVQLinear: {exc}") from exc
        if groups <= 0:
            raise ValueError("GPTVQLinear requires at least one weight group.")
        self._packed_validated = False
        if register_buffers:
            self._allocate_buffers(bias=bias)
        elif not bias:
            self.bias = None

    # ------------------------------------------------------------------ buffers
    def _allocate_buffers(self, *, bias: bool) -> None:
        n, k = self.out_features, self.in_features
        device = getattr(self, "device", None)
        if not isinstance(device, (torch.device, str)):
            device = torch.get_default_device()
        groups = gptvq_group_count(
            n,
            k,
            group_rows=self.group_rows,
            group_columns=self.group_columns,
        )
        with torch.inference_mode(False):
            self.register_buffer(
                "gptvq_indices",
                torch.zeros(
                    (groups, GPTVQ_GROUP_BYTES),
                    dtype=torch.uint8,
                    device=device,
                ),
            )
            self.register_buffer(
                "gptvq_codebook",
                torch.zeros(
                    (groups, GPTVQ_CODEBOOK_SIZE, self.vector_size),
                    dtype=torch.int8,
                    device=device,
                ),
            )
            self.register_buffer(
                "gptvq_codebook_scale",
                torch.ones((groups,), dtype=torch.float32, device=device),
            )
            if bias:
                self.register_buffer("bias", torch.zeros(n, dtype=torch.float32, device=device))
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """GPTVQ keeps no decoded weight cache; nothing to clear."""

    # ------------------------------------------------------------------ packing
    def pack(self, linear: nn.Module = None, *, gptvq_result=None, **kwargs):
        """Copy a :class:`GPTVQQuantResult` payload into the buffers."""

        del kwargs
        if gptvq_result is None:
            raise ValueError("GPTVQLinear.pack requires a `gptvq_result` from the GPTVQ quantizer.")
        if int(gptvq_result.bits) != int(self.bits):
            raise ValueError(
                f"GPTVQLinear `{self.name}`: built for {self.bits}-bit codes but the "
                f"result is {gptvq_result.bits}-bit."
            )
        if int(gptvq_result.in_features) != self.in_features:
            raise ValueError(
                f"GPTVQLinear `{self.name}`: in_features {self.in_features} != result {gptvq_result.in_features}."
            )
        if int(gptvq_result.out_features) != self.out_features:
            raise ValueError(
                f"GPTVQLinear `{self.name}`: out_features {self.out_features} != result {gptvq_result.out_features}."
            )
        if int(gptvq_result.group_size) != self.group_size:
            raise ValueError(
                f"GPTVQLinear `{self.name}`: group_size {self.group_size} != result {gptvq_result.group_size}."
            )
        for field, expected in (
            ("group_rows", self.group_rows),
            ("group_columns", self.group_columns),
            ("vector_size", self.vector_size),
            ("index_bits", self.index_bits),
        ):
            actual = getattr(gptvq_result, field, None)
            if actual is None or int(actual) != expected:
                raise ValueError(f"GPTVQLinear `{self.name}`: {field} {expected} != result {actual}.")
        layout_version = getattr(gptvq_result, "layout_version", None)
        if layout_version != self.layout_version:
            raise ValueError(
                f"GPTVQLinear `{self.name}`: layout_version {self.layout_version!r} != result {layout_version!r}."
            )
        validate_gptvq_tensors(
            gptvq_result.indices,
            gptvq_result.codebook,
            gptvq_result.codebook_scale,
            out_features=self.out_features,
            in_features=self.in_features,
            group_rows=self.group_rows,
            group_columns=self.group_columns,
            vector_size=self.vector_size,
            index_bits=self.index_bits,
        )
        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if not self._bias_enabled:
                raise ValueError(f"GPTVQLinear `{self.name}`: received a bias but was built without one.")
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(f"GPTVQLinear `{self.name}`: bias must have {self.out_features} entries.")
            source = bias.detach().to(dtype=torch.float64)
            stored_bias = source.to(dtype=torch.float32)
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError(f"GPTVQLinear `{getattr(self, 'name', '')}`: bias must be finite.")
            if not torch.equal(stored_bias.to(torch.float64), source):
                raise ValueError(
                    f"GPTVQLinear `{getattr(self, 'name', '')}`: bias values cannot be stored exactly as float32."
                )
        if not hasattr(self, "gptvq_indices"):
            self._allocate_buffers(bias=self._bias_enabled)
        self._packed_validated = False
        device = self.gptvq_indices.device
        self.gptvq_indices.data.copy_(gptvq_result.indices.to(device=device))
        self.gptvq_codebook.data.copy_(gptvq_result.codebook.to(device=device))
        self.gptvq_codebook_scale.data.copy_(gptvq_result.codebook_scale.to(device=device, dtype=torch.float32))
        if stored_bias is not None:
            self.bias.data.copy_(stored_bias.to(device=device))
        self._validate_loaded_state()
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
        validate_gptvq_tensors(
            self.gptvq_indices,
            self.gptvq_codebook,
            self.gptvq_codebook_scale,
            out_features=self.out_features,
            in_features=self.in_features,
            group_rows=self.group_rows,
            group_columns=self.group_columns,
            vector_size=self.vector_size,
            index_bits=self.index_bits,
        )
        bias = getattr(self, "bias", None)
        if bias is not None and bias.dtype != torch.float32:
            raise ValueError(f"GPTVQLinear `{self.name}`: bias must be float32, got {bias.dtype}.")
        if bias is not None and not bool(torch.isfinite(bias).all()):
            raise ValueError(f"GPTVQLinear `{getattr(self, 'name', '')}`: bias must be finite.")
        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    # ------------------------------------------------------------------ decode
    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode ``[out_features, in_features]`` in wide precision."""

        dtype = torch.float32 if dtype is None else dtype
        if not self._packed_validated:
            self._validate_loaded_state()
        decoded = decode_gptvq_weight(
            self.gptvq_indices,
            self.gptvq_codebook,
            self.gptvq_codebook_scale,
            out_features=self.out_features,
            in_features=self.in_features,
            group_rows=self.group_rows,
            group_columns=self.group_columns,
            vector_size=self.vector_size,
            index_bits=self.index_bits,
            dtype=torch.float64,
        )
        return decoded.to(dtype)

    def _decoded_rows(
        self,
        start: int,
        stop: int,
    ) -> torch.Tensor:
        if start % self.group_rows != 0 or stop % self.group_rows != 0:
            raise ValueError(
                "GPTVQLinear decode tiles must align to whole row groups: "
                f"start={start}, stop={stop}, group_rows={self.group_rows}."
            )
        groups_per_row_block = self.in_features // self.group_columns
        group_start = (start // self.group_rows) * groups_per_row_block
        group_stop = (stop // self.group_rows) * groups_per_row_block
        decoded_table = (
            self.gptvq_codebook[group_start:group_stop].to(torch.float32)
            * self.gptvq_codebook_scale[group_start:group_stop][:, None, None]
        )
        return _decode_gptvq_groups(
            self.gptvq_indices[group_start:group_stop],
            decoded_table,
            out_features=stop - start,
            in_features=self.in_features,
            group_rows=self.group_rows,
            group_columns=self.group_columns,
            vector_size=self.vector_size,
            dtype=torch.float32,
        )

    # ------------------------------------------------------------------ forward
    # This inference backend must release decoded tiles even in grad mode.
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
        flat_x = x.reshape(rows, self.in_features)
        rows_per_tile = max(
            self.group_rows,
            (self.DECODE_TILE_VALUES // max(1, self.in_features) // self.group_rows) * self.group_rows,
        )
        budget_rows = max(
            1, self.ACTIVATION_CHUNK_BYTES // max(1, self.in_features * 4)
        )
        if dtype == torch.float32 or rows <= budget_rows:
            chunk_rows = rows
        else:
            chunks = min(
                self.ACTIVATION_MAX_CHUNKS,
                (rows + budget_rows - 1) // budget_rows,
            )
            chunk_rows = (rows + chunks - 1) // chunks
        # Stage each wide tile directly into the visible output instead of
        # retaining every tile or a full FP32 activation plane beside it.
        out = torch.empty((rows, self.out_features), dtype=dtype, device=x.device)
        with fp32_epilogue_context(x.device.type):
            for start in range(0, self.out_features, rows_per_tile):
                stop = min(start + rows_per_tile, self.out_features)
                weight = self._decoded_rows(start, stop)
                bias_tile = None if self.bias is None else self.bias[start:stop]
                for row_start in range(0, rows, chunk_rows):
                    row_stop = min(row_start + chunk_rows, rows)
                    flat = flat_x[row_start:row_stop].to(torch.float32)
                    y = torch.nn.functional.linear(flat, weight)
                    if bias_tile is not None:
                        y.add_(bias_tile)
                    out[row_start:row_stop, start:stop].copy_(y)
                    del flat, y
                del weight
        return out.reshape(*x.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, "
            f"group_rows={self.group_rows}, group_columns={self.group_columns}, "
            f"vector_size={self.vector_size}, index_bits={self.index_bits}, "
            f"bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["GPTVQLinear"]
