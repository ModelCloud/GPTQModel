# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""AAAC adaptive two-table codebook linear (portable Torch decode).

The module keeps packed 4-bit indices, per-group positive scales, two BF16
codebooks and an optional per-selection-group table bitmap.  No dense decoded
weight is cached: ``forward`` decodes bounded output-row tiles in FP32, adds
the canonical FP32 bias once, and casts back to the activation dtype.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.aaac_codec import (
    AAAC_GROUP_SIZES,
    AAAC_LAYOUT_VERSION,
    AAAC_NUM_TABLES,
    AAAC_TABLE_SIZE,
    decode_weight,
    decode_weight_tile,
    padded_in_features,
    scale_group_count,
    scale_type_for_group_size,
    selection_group_count,
    validate_aaac_tensors,
)
from ...quantization.aaac_codec import (
    payload_bytes as aaac_payload_bytes,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import aaac_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


class AAACLinear(WeightOnlyQuantLinear):
    """AAAC adaptive codebook linear (portable Torch decode)."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "aaac_indices",
        "aaac_scales",
        "aaac_tables",
        "aaac_selection",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "aaac_indices",
        "aaac_scales",
        "aaac_tables",
    )

    SUPPORTS_BACKENDS = [BACKEND.AAAC_TORCH]
    SUPPORTS_METHODS = [METHOD.AAAC]
    SUPPORTS_FORMATS = {FORMAT.AAAC: 100}
    SUPPORTS_BITS = [4]
    SUPPORTS_GROUP_SIZE = list(AAAC_GROUP_SIZES)
    SUPPORTS_DESC_ACT = [False]
    SUPPORTS_SYM = [False]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = (
        "AAAC decodes adaptive codebook rows per output tile inside forward."
    )
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_DEVICES = [DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

    REQUIRES_FORMAT_V2 = False
    QUANT_TYPE = "aaac"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    MODEL_DTYPE_BUFFERS = ()

    PACK_ARGS = ()
    DECODE_TILE_VALUES = 1 << 20

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return aaac_tensor_rules(module_config)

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
        selection_group_size: int = 16,
        scale_type: str = "auto",
        layout_version: str = AAAC_LAYOUT_VERSION,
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
            selection_group_size=selection_group_size,
            scale_type=scale_type,
            layout_version=layout_version,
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
        selection_group_size: int = 16,
        scale_type: str = "auto",
        layout_version: str = AAAC_LAYOUT_VERSION,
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
                f"{cls} only supports asymmetric `[False]` grids: actual sym = `{sym}`"
            )
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size not in (16, 128):
            return False, NotImplementedError(
                f"{cls} only supports group_size `[16, 128]`: actual group_size = `{group_size}`"
            )
        if (
            isinstance(selection_group_size, bool)
            or not isinstance(selection_group_size, int)
            or selection_group_size <= 0
            or group_size % selection_group_size != 0
        ):
            return False, ValueError(
                f"{cls}: `selection_group_size` must be a positive divisor of "
                f"group_size {group_size}, got {selection_group_size!r}."
            )
        if layout_version != AAAC_LAYOUT_VERSION:
            return False, ValueError(
                f"{cls}: unsupported AAAC layout_version {layout_version!r}; "
                f"expected {AAAC_LAYOUT_VERSION!r}."
            )
        expected_scale_type = scale_type_for_group_size(group_size)
        if scale_type not in ("auto", expected_scale_type):
            return False, ValueError(
                f"{cls}: scale_type {scale_type!r} does not match group_size {group_size} "
                f"(expected {expected_scale_type!r})."
            )
        for name, value in (("in_features", in_features), ("out_features", out_features)):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                return False, ValueError(
                    f"{cls}: `{name}` must be a positive integer, got {value!r}."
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
        selection_group_size: int = 16,
        scale_type: str = "auto",
        format: FORMAT = FORMAT.AAAC,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.AAAC_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
        layout_version: str = AAAC_LAYOUT_VERSION,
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
            selection_group_size=selection_group_size,
            scale_type=scale_type,
            layout_version=layout_version,
        )
        if err is not None:
            raise err
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = requested_group_size
        self.group_size = requested_group_size
        self.selection_group_size = int(selection_group_size)
        self.desc_act = False
        self.sym = False
        self.scale_type = scale_type_for_group_size(requested_group_size)
        self.layout_version = layout_version
        if self.bits != 4:
            raise ValueError(f"AAACLinear supports bits [4], got {self.bits!r}.")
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
        padded = padded_in_features(k, self.group_size)
        scale_groups = scale_group_count(k, self.group_size)
        scale_bytes = 2 if self.scale_type == "fp16" else 1
        with torch.inference_mode(False):
            self.register_buffer(
                "aaac_indices",
                torch.zeros((n, padded // 2), dtype=torch.uint8, device=device),
            )
            self.register_buffer(
                "aaac_scales",
                torch.zeros((n, scale_groups, scale_bytes), dtype=torch.uint8, device=device),
            )
            self.register_buffer(
                "aaac_tables",
                torch.zeros((AAAC_NUM_TABLES, AAAC_TABLE_SIZE), dtype=torch.bfloat16, device=device),
            )
            if self.selection_group_size < self.group_size:
                selection_groups = selection_group_count(
                    k, self.group_size, self.selection_group_size
                )
                bytes_per_matrix = (n * selection_groups + 7) // 8
            else:
                bytes_per_matrix = 0
            self.register_buffer(
                "aaac_selection",
                torch.zeros((bytes_per_matrix,), dtype=torch.uint8, device=device),
            )
            if bias:
                self.register_buffer(
                    "bias", torch.zeros(n, dtype=torch.float32, device=device)
                )
            else:
                self.bias = None

    def checkpoint_required_buffers(self):
        required = tuple(self.CHECKPOINT_REQUIRED_BUFFERS)
        if self.selection_group_size < self.group_size:
            required = required + ("aaac_selection",)
        return required

    def clear_weight_cache(self) -> None:
        """AAAC keeps no decoded weight cache; nothing to clear."""

    # ------------------------------------------------------------------ packing
    def pack(self, linear: nn.Module = None, *, aaac_result=None, **kwargs):
        """Copy an AAAC result payload into the persistent buffers."""

        del kwargs
        if aaac_result is None:
            raise ValueError(
                "AAACLinear.pack requires an `aaac_result` from the AAAC quantizer."
            )
        result = aaac_result
        if int(result.bits) != int(self.bits):
            raise ValueError(
                f"AAACLinear `{self.name}`: built for {self.bits}-bit codes but the "
                f"result is {result.bits}-bit."
            )
        if int(result.in_features) != self.in_features:
            raise ValueError(
                f"AAACLinear `{self.name}`: in_features {self.in_features} != "
                f"result {result.in_features}."
            )
        if int(result.out_features) != self.out_features:
            raise ValueError(
                f"AAACLinear `{self.name}`: out_features {self.out_features} != "
                f"result {result.out_features}."
            )
        if int(result.group_size) != self.group_size:
            raise ValueError(
                f"AAACLinear `{self.name}`: group_size {self.group_size} != "
                f"result {result.group_size}."
            )
        if int(result.selection_group_size) != self.selection_group_size:
            raise ValueError(
                f"AAACLinear `{self.name}`: selection_group_size "
                f"{self.selection_group_size} != result {result.selection_group_size}."
            )
        if result.scale_type != self.scale_type:
            raise ValueError(
                f"AAACLinear `{self.name}`: scale_type {self.scale_type!r} != "
                f"result {result.scale_type!r}."
            )
        if result.layout_version != self.layout_version:
            raise ValueError(
                f"AAACLinear `{self.name}`: layout_version {self.layout_version!r} != "
                f"result {result.layout_version!r}."
            )
        selection = getattr(result, "selection", None)
        if self.selection_group_size == self.group_size:
            # Selection is stored in the scale sign bit for S == g; any
            # solver-side selection tensor is not part of the payload.
            selection = None
        validate_aaac_tensors(
            result.indices,
            result.scales,
            result.tables,
            selection,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            selection_group_size=self.selection_group_size,
        )
        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"AAACLinear `{getattr(self, 'name', '')}`: bias must have "
                    f"{self.out_features} entries."
                )
            if hasattr(self, "aaac_indices") and self.bias is None:
                raise ValueError(
                    f"AAACLinear `{getattr(self, 'name', '')}`: received a bias but was "
                    "built without one."
                )
            source = bias.detach().to(dtype=torch.float64)
            stored_bias = source.to(dtype=torch.float32)
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError(
                    f"AAACLinear `{getattr(self, 'name', '')}`: bias must be finite."
                )
            if not torch.equal(stored_bias.to(torch.float64), source):
                raise ValueError(
                    f"AAACLinear `{getattr(self, 'name', '')}`: bias values cannot be "
                    "stored exactly as float32."
                )
        if not hasattr(self, "aaac_indices"):
            self._allocate_buffers(bias=bias is not None)
        device = self.aaac_indices.device
        self.aaac_indices.data.copy_(result.indices.to(device=device))
        self.aaac_scales.data.copy_(result.scales.to(device=device))
        self.aaac_tables.data.copy_(result.tables.to(device=device))
        if self.selection_group_size < self.group_size:
            self.aaac_selection.data.copy_(selection.to(device=device))
        elif self.aaac_selection.numel() != 0:
            self.aaac_selection.data = self.aaac_selection.data[:0]
        if stored_bias is not None:
            self.bias.data.copy_(stored_bias.to(device=device))
        self._packed_validated = True
        self.clear_weight_cache()

    # ------------------------------------------------------------------ validation
    def _load_from_state_dict(self, *args, **kwargs):
        self._packed_validated = False
        super()._load_from_state_dict(*args, **kwargs)

    def _validate_loaded_state(self) -> None:
        self._packed_validated = False
        if self.checkpoint_payload_is_meta():
            return
        selection = (
            getattr(self, "aaac_selection", None)
            if self.selection_group_size < self.group_size
            else None
        )
        validate_aaac_tensors(
            self.aaac_indices,
            self.aaac_scales,
            self.aaac_tables,
            selection,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            selection_group_size=self.selection_group_size,
        )
        bias = getattr(self, "bias", None)
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"AAACLinear `{getattr(self, 'name', '')}`: bias must have "
                    f"{self.out_features} entries."
                )
            if bias.dtype != torch.float32:
                raise ValueError(
                    f"AAACLinear `{getattr(self, 'name', '')}`: bias must be float32, "
                    f"got {bias.dtype}."
                )
            if not bool(torch.isfinite(bias).all()):
                raise ValueError(
                    f"AAACLinear `{getattr(self, 'name', '')}`: bias must be finite."
                )
        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    # ------------------------------------------------------------------ decode
    def payload_bytes(self) -> int:
        size = aaac_payload_bytes(
            self.out_features,
            self.in_features,
            self.group_size,
            self.selection_group_size,
        )
        bias = getattr(self, "bias", None)
        if bias is not None:
            size += bias.numel() * bias.element_size()
        return size

    def _decoded_rows(self, start: int, stop: int) -> torch.Tensor:
        selection = (
            self.aaac_selection
            if self.selection_group_size < self.group_size
            else None
        )
        return decode_weight_tile(
            self.aaac_indices,
            self.aaac_scales,
            self.aaac_tables,
            selection,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            selection_group_size=self.selection_group_size,
            row_start=start,
            row_end=stop,
        )

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode the ``[out_features, in_features]`` dense weight."""

        dtype = torch.float32 if dtype is None else dtype
        selection = (
            getattr(self, "aaac_selection", None)
            if self.selection_group_size < self.group_size
            else None
        )
        decoded = decode_weight(
            self.aaac_indices,
            self.aaac_scales,
            self.aaac_tables,
            selection,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            selection_group_size=self.selection_group_size,
        )
        return decoded.to(dtype)

    def effective_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        return self.dequantize_weight(dtype=dtype)

    def _linear_tile(
        self, x: torch.Tensor, start: int, stop: int, *, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weight = self._decoded_rows(start, stop)
        if out is None:
            return torch.nn.functional.linear(x, weight)
        return torch.nn.functional.linear(x, weight, out=out)

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        empty = self.empty_linear_output(x)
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
        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        with fp32_epilogue_context(x.device.type):
            flat = x.reshape(rows, self.in_features).to(torch.float32)
            bias = self.bias
            tracks_grad = torch.is_grad_enabled() and (
                flat.requires_grad
                or self.aaac_indices.requires_grad
                or self.aaac_scales.requires_grad
                or self.aaac_tables.requires_grad
                or (self.aaac_selection is not None and self.aaac_selection.requires_grad)
                or (bias is not None and bias.requires_grad)
            )
            if not tracks_grad:
                out = torch.empty(
                    (rows, self.out_features),
                    dtype=torch.float32,
                    device=x.device,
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
            if len(chunks) == 1:
                out = chunks[0]
            else:
                out = torch.cat(chunks, dim=-1)
            del chunks
            if bias is not None:
                out = out + bias
            return out.reshape(*x.shape[:-1], self.out_features).to(dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, "
            f"selection_group_size={self.selection_group_size}, "
            f"bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["AAACLinear"]
