# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OWQ linear layer for the ``owq-v1`` packed layout.

The module keeps packed low-bit codes, per-row affine scales/zeros, and the
high-precision weak-column payload. It never retains a dense decoded weight:
``forward`` decodes bounded output-row tiles, accumulates in FP32, adds the
weak-column contribution and bias once, then casts to the input dtype.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.owq_codec import (
    LAYOUT_ID,
    OWQ_BITS,
    _build_unpack_plan,
    _decode_rows_validated,
    _unpack_zeros_unchecked,
    decode_owq_weight,
    pack_codes,
    pack_zeros,
    packed_words,
    validate_owq_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import owq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


_STORAGE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class OWQLinear(WeightOnlyQuantLinear):
    """OWQ mixed-precision linear (portable Torch tile decode)."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "owq_qweight",
        "owq_scales",
        "owq_zeros",
        "owq_weak_weight",
        "owq_weak_indices",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "owq_qweight",
        "owq_scales",
        "owq_zeros",
        "owq_weak_weight",
        "owq_weak_indices",
    )
    VARIABLE_SHAPE_BUFFERS = ("owq_weak_weight", "owq_weak_indices")


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.OWQ_TORCH,),
        methods=(METHOD.OWQ,),
        formats={FORMAT.OWQ: 100},
        bits=tuple(OWQ_BITS),
        desc_act=(False,),
        sym=(False,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="OWQ decodes packed codes per tile inside forward.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "owq"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    # Preserve checkpoint tensor dtypes independently of the activation dtype.
    MODEL_DTYPE_BUFFERS = ()

    # At most 2^20 FP32 values of decoded weight per tile.
    DECODE_TILE_VALUES = 1 << 20

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return owq_tensor_rules(module_config)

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
        bits: int = 3,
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
        if bits not in OWQ_BITS:
            return False, NotImplementedError(
                f"{cls} only supports bits {OWQ_BITS}: actual bits = `{bits}`"
            )
        if desc_act not in (False, None):
            return False, NotImplementedError(
                f"{cls} only supports desc_act `[False]`: actual desc_act = `{desc_act}`"
            )
        if sym is not False:
            return False, NotImplementedError(
                f"{cls} only supports symmetric `[False]` quantization: actual sym = `{sym}`"
            )
        if isinstance(group_size, bool) or group_size != -1:
            return False, NotImplementedError(
                f"{cls} only supports ungrouped `group_size=-1`: actual group_size = `{group_size}`"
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
        sym: bool = False,
        format: FORMAT = FORMAT.OWQ,
        pack_dtype: torch.dtype = torch.int32,
        weak_columns: int = 0,
        layout_version: str = LAYOUT_ID,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.OWQ_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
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
        if isinstance(weak_columns, bool) or not isinstance(weak_columns, int):
            raise TypeError(
                f"OWQLinear: `weak_columns` must be an integer, got {weak_columns!r}."
            )
        if weak_columns < 0 or weak_columns > self.in_features:
            raise ValueError(
                f"OWQLinear: `weak_columns` must lie in [0, {self.in_features}], "
                f"got {weak_columns}."
            )
        if layout_version != LAYOUT_ID:
            raise ValueError(
                f"OWQLinear: `layout_version` must be {LAYOUT_ID!r}, got {layout_version!r}."
            )
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = requested_group_size
        self.group_size = requested_group_size
        self.desc_act = bool(desc_act)
        self.sym = bool(sym)
        self.weak_columns = int(weak_columns)
        self.layout_version = layout_version
        if self.bits not in OWQ_BITS:
            raise ValueError(
                f"OWQLinear supports bits {OWQ_BITS}, got {self.bits!r}."
            )
        self.storage_dtype = dtype if dtype in _STORAGE_DTYPES else torch.float16
        self._packed_validated = False
        if register_buffers:
            self._allocate_buffers(
                bias=bias,
                storage_dtype=self.storage_dtype,
                weak_columns=self.weak_columns,
                bias_dtype=bias_dtype if bias_dtype is not None else self.storage_dtype,
            )
        elif not bias:
            self.bias = None

    # ------------------------------------------------------------------ buffers
    def _allocate_buffers(
        self,
        *,
        bias: bool,
        storage_dtype: torch.dtype,
        weak_columns: int,
        bias_dtype: Optional[torch.dtype] = None,
    ) -> None:
        if storage_dtype not in _STORAGE_DTYPES:
            raise ValueError(f"OWQ storage dtype must be one of {_STORAGE_DTYPES}.")
        n, k = self.out_features, self.in_features
        device = getattr(self, "device", None)
        if not isinstance(device, (torch.device, str)):
            device = torch.get_default_device()
        with torch.inference_mode(False):
            self.register_buffer(
                "owq_qweight",
                torch.zeros(
                    (n, packed_words(k, self.bits)),
                    dtype=torch.int32,
                    device=device,
                ),
            )
            self.register_buffer(
                "owq_scales",
                torch.ones((n,), dtype=storage_dtype, device=device),
            )
            self.register_buffer(
                "owq_zeros",
                torch.zeros(((n + 1) // 2,), dtype=torch.uint8, device=device),
            )
            self.register_buffer(
                "owq_weak_weight",
                torch.zeros((n, weak_columns), dtype=storage_dtype, device=device),
            )
            self.register_buffer(
                "owq_weak_indices",
                torch.arange(weak_columns, dtype=torch.int32, device=device),
            )
            if bias:
                bias_width = bias_dtype if bias_dtype in _STORAGE_DTYPES else torch.float16
                self.register_buffer(
                    "bias", torch.zeros(n, dtype=bias_width, device=device)
                )
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """OWQ retains no decoded weight cache; drop the unpack plan."""

        self._unpack_plan = None

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_unpack_plan", None)
        return state

    # ------------------------------------------------------------------ packing
    def pack(self, linear: nn.Module = None, *, owq_result=None, **kwargs):
        """Copy an :class:`OWQQuantResult` payload into the module buffers."""

        del kwargs
        if owq_result is None:
            raise ValueError(
                "OWQLinear.pack requires an `owq_result` from the OWQ quantizer."
            )
        if int(owq_result.bits) != int(self.bits):
            raise ValueError(
                f"OWQLinear `{self.name}`: built for {self.bits}-bit codes but the "
                f"result is {owq_result.bits}-bit."
            )
        if int(owq_result.in_features) != self.in_features:
            raise ValueError(
                f"OWQLinear `{self.name}`: in_features {self.in_features} != "
                f"result {owq_result.in_features}."
            )
        if int(owq_result.out_features) != self.out_features:
            raise ValueError(
                f"OWQLinear `{self.name}`: out_features {self.out_features} != "
                f"result {owq_result.out_features}."
            )
        has_buffers = hasattr(self, "owq_qweight")
        if has_buffers and int(owq_result.weak_columns) != self.weak_columns:
            raise ValueError(
                f"OWQLinear `{self.name}`: weak_columns {self.weak_columns} != "
                f"result {owq_result.weak_columns}."
            )
        if owq_result.layout_version != self.layout_version:
            raise ValueError(
                f"OWQLinear `{self.name}`: layout_version {self.layout_version!r} != "
                f"result {owq_result.layout_version!r}."
            )
        packed_codes = pack_codes(owq_result.codes, self.bits)
        packed_zeros = pack_zeros(owq_result.zeros, self.bits)
        validate_owq_tensors(
            packed_codes,
            owq_result.scales,
            packed_zeros,
            owq_result.weak_indices,
            owq_result.weak_weight,
            in_features=self.in_features,
            out_features=self.out_features,
            bits=self.bits,
        )
        if owq_result.scales.dtype not in _STORAGE_DTYPES:
            raise ValueError(
                f"OWQLinear `{self.name}`: unsupported storage dtype "
                f"{owq_result.scales.dtype}."
            )

        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"OWQLinear `{self.name}`: bias must have {self.out_features} entries."
                )
            if bias.dtype not in _STORAGE_DTYPES:
                raise ValueError(
                    f"OWQLinear `{self.name}`: bias dtype must be float16/bfloat16/float32."
                )
            stored_bias = bias.detach().clone()
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError(f"OWQLinear `{self.name}`: bias must be finite.")

        storage_dtype = owq_result.scales.dtype
        if has_buffers:
            if self.owq_scales.dtype != storage_dtype:
                raise ValueError(
                    f"OWQLinear `{self.name}`: existing scales dtype "
                    f"{self.owq_scales.dtype} does not match result {storage_dtype}."
                )
            if self.weak_columns != int(owq_result.weak_columns):
                raise ValueError(f"OWQLinear `{self.name}`: weak-column count changed.")
            if stored_bias is not None and self.bias is None:
                raise ValueError(
                    f"OWQLinear `{self.name}`: received a bias but was built without one."
                )
        else:
            self.weak_columns = int(owq_result.weak_columns)
            self._allocate_buffers(
                bias=bias is not None,
                storage_dtype=storage_dtype,
                weak_columns=self.weak_columns,
                bias_dtype=None if stored_bias is None else stored_bias.dtype,
            )

        device = self.owq_qweight.device
        self.owq_qweight.data.copy_(packed_codes.to(device=device))
        self.owq_scales.data.copy_(owq_result.scales.to(device=device))
        self.owq_zeros.data.copy_(packed_zeros.to(device=device))
        self.owq_weak_weight.data.copy_(owq_result.weak_weight.to(device=device))
        self.owq_weak_indices.data.copy_(owq_result.weak_indices.to(device=device))
        if stored_bias is not None:
            if self.bias.dtype == stored_bias.dtype:
                self.bias.copy_(stored_bias.to(device=device))
            else:
                self.bias = stored_bias.to(device=device)
        self._packed_validated = True
        self.clear_weight_cache()

    # ------------------------------------------------------------------ validation
    def _load_from_state_dict(self, *args, **kwargs):
        self._packed_validated = False
        self.clear_weight_cache()
        super()._load_from_state_dict(*args, **kwargs)

    def _validate_loaded_state(self) -> None:
        self._packed_validated = False
        if self.checkpoint_payload_is_meta():
            return
        validate_owq_tensors(
            self.owq_qweight,
            self.owq_scales,
            self.owq_zeros,
            self.owq_weak_indices,
            self.owq_weak_weight,
            in_features=self.in_features,
            out_features=self.out_features,
            bits=self.bits,
        )
        bias = getattr(self, "bias", None)
        if bias is not None and not bool(torch.isfinite(bias).all()):
            raise ValueError(f"{type(self).__name__}({self.name}): bias must be finite.")
        self.weak_columns = int(self.owq_weak_indices.shape[0])
        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    # ------------------------------------------------------------------ decode
    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        target = torch.float32 if dtype is None else dtype
        decoded = decode_owq_weight(
            self.owq_qweight,
            self.owq_scales,
            self.owq_zeros,
            self.owq_weak_indices,
            self.owq_weak_weight,
            in_features=self.in_features,
            out_features=self.out_features,
            bits=self.bits,
        )
        return decoded.to(dtype=target)

    def _get_unpack_plan(self):
        device = self.owq_qweight.device
        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        key = (self.bits, device, stream)
        cached = getattr(self, "_unpack_plan", None)
        if cached is None or cached[0] != key:
            # The plan's tensors are produced asynchronously on this stream.
            # Keep one snapshot and rebuild when called from another stream.
            cached = (key, _build_unpack_plan(self.bits, device))
            self._unpack_plan = cached
        return cached[1]

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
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
        flat = x.reshape(rows, self.in_features).to(torch.float32)
        zero_points = _unpack_zeros_unchecked(self.owq_zeros, self.out_features)
        plan = self._get_unpack_plan()
        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        weak_indices = (
            self.owq_weak_indices.to(torch.long)
            if self.weak_columns
            else None
        )
        weak_input = (
            flat.index_select(1, weak_indices)
            if weak_indices is not None
            else None
        )

        def tile_output(
            start: int,
            stop: int,
            activations: torch.Tensor,
            selected: Optional[torch.Tensor],
            selected_activations: Optional[torch.Tensor],
        ) -> torch.Tensor:
            weight = _decode_rows_validated(
                self.owq_qweight,
                self.owq_scales,
                zero_points,
                start=start,
                stop=stop,
                in_features=self.in_features,
                bits=self.bits,
                dtype=torch.float32,
                plan=plan,
            )
            y = torch.nn.functional.linear(activations, weight)
            del weight
            if selected is not None:
                weak_weight = self.owq_weak_weight[start:stop].to(torch.float32)
                y = y + torch.matmul(selected_activations, weak_weight.t())
                del weak_weight
            if self.bias is not None:
                y = y + self.bias[start:stop].to(torch.float32)
            return y

        if self.out_features <= rows_per_tile:
            with fp32_epilogue_context(x.device.type):
                out = tile_output(0, self.out_features, flat, weak_indices, weak_input)
            del flat, weak_input
            return out.reshape(*x.shape[:-1], self.out_features).to(dtype)

        out = torch.empty((rows, self.out_features), dtype=dtype, device=x.device)
        with fp32_epilogue_context(x.device.type):
            for start in range(0, self.out_features, rows_per_tile):
                stop = min(start + rows_per_tile, self.out_features)
                y = tile_output(start, stop, flat, weak_indices, weak_input)
                out[:, start:stop].copy_(y)
                del y
        del flat, weak_input
        return out.reshape(*x.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, weak_columns={self.weak_columns}, "
            f"bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["OWQLinear"]
