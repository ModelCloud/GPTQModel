# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""QUIK linear layer for the ``quik-v1`` mixed-precision layout.

The module stores packed low-bit codes, per-row symmetric scales, full
precision outlier-column weights, a static row sum, and the column
permutation.  No dense decoded weight is retained between calls.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.quik_codec import (
    LAYOUT_ID,
    QUIK_ACTIVATION_BITS,
    QUIK_BITS,
    decode_quik_rows,
    decode_quik_weight,
    pack_codes,
    packed_words,
    unpack_codes,
    validate_quik_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import quik_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


_STORAGE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class QUIKLinear(WeightOnlyQuantLinear):
    """QUIK mixed-precision linear with portable Torch decode."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "quik_qweight",
        "quik_scales",
        "quik_kept_weight",
        "quik_perm",
        "quik_inv_perm",
        "quik_rows_sum",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "quik_qweight",
        "quik_scales",
        "quik_kept_weight",
        "quik_perm",
        "quik_inv_perm",
        "quik_rows_sum",
    )
    VARIABLE_SHAPE_BUFFERS = ("quik_qweight", "quik_kept_weight")

    SUPPORTS_BACKENDS = [BACKEND.QUIK_TORCH]
    SUPPORTS_METHODS = [METHOD.QUIK]
    SUPPORTS_FORMATS = {FORMAT.QUIK: 100}
    SUPPORTS_BITS = list(QUIK_BITS)
    SUPPORTS_DESC_ACT = [False]
    SUPPORTS_SYM = [False]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = "QUIK decodes packed codes per tile inside forward."
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_DEVICES = [DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

    REQUIRES_FORMAT_V2 = False
    QUANT_TYPE = "quik"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    MODEL_DTYPE_BUFFERS = ()

    # At most 2^20 FP32 values of decoded weight per tile.
    DECODE_TILE_VALUES = 1 << 20

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return quik_tensor_rules(module_config)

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
        if bits not in QUIK_BITS:
            return False, NotImplementedError(
                f"{cls} only supports bits {QUIK_BITS}: actual bits = `{bits}`"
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
        format: FORMAT = FORMAT.QUIK,
        pack_dtype: torch.dtype = torch.int32,
        kept_columns: int = 0,
        keep_ratio: Optional[float] = None,
        activation_bits: int = 16,
        layout_version: str = LAYOUT_ID,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.QUIK_TORCH,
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
        if isinstance(kept_columns, bool) or not isinstance(kept_columns, int):
            raise TypeError(
                f"QUIKLinear: `kept_columns` must be an integer, got {kept_columns!r}."
            )
        if keep_ratio is not None:
            if (
                isinstance(keep_ratio, bool)
                or not isinstance(keep_ratio, (int, float))
                or not 0.0 <= float(keep_ratio) <= 1.0
            ):
                raise ValueError("QUIKLinear: `keep_ratio` must lie in [0, 1].")
            if kept_columns == 0:
                kept_columns = int(round(float(keep_ratio) * self.in_features))
        if kept_columns < 0 or kept_columns > self.in_features:
            raise ValueError(
                f"QUIKLinear: `kept_columns` must lie in [0, {self.in_features}], "
                f"got {kept_columns}."
            )
        if (
            isinstance(activation_bits, bool)
            or activation_bits not in QUIK_ACTIVATION_BITS
        ):
            raise ValueError(
                f"QUIKLinear: `activation_bits` must be one of {QUIK_ACTIVATION_BITS}, "
                f"got {activation_bits!r}."
            )
        if layout_version != LAYOUT_ID:
            raise ValueError(
                f"QUIKLinear: `layout_version` must be {LAYOUT_ID!r}, got {layout_version!r}."
            )
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = requested_group_size
        self.group_size = requested_group_size
        self.desc_act = bool(desc_act)
        self.sym = bool(sym)
        self.kept_columns = int(kept_columns)
        self.activation_bits = int(activation_bits)
        self.layout_version = layout_version
        if self.bits not in QUIK_BITS:
            raise ValueError(f"QUIKLinear supports bits {QUIK_BITS}, got {self.bits!r}.")
        self.storage_dtype = dtype if dtype in _STORAGE_DTYPES else torch.float16
        self._packed_validated = False
        if register_buffers:
            self._allocate_buffers(
                bias=bias,
                storage_dtype=self.storage_dtype,
                kept_columns=self.kept_columns,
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
        kept_columns: int,
        bias_dtype: Optional[torch.dtype] = None,
    ) -> None:
        if storage_dtype not in _STORAGE_DTYPES:
            raise ValueError(f"QUIK storage dtype must be one of {_STORAGE_DTYPES}.")
        n, k = self.out_features, self.in_features
        low_columns = k - kept_columns
        device = getattr(self, "device", None)
        if not isinstance(device, (torch.device, str)):
            device = torch.get_default_device()
        with torch.inference_mode(False):
            self.register_buffer(
                "quik_qweight",
                torch.zeros(
                    (n, packed_words(low_columns, self.bits)),
                    dtype=torch.int32,
                    device=device,
                ),
            )
            self.register_buffer(
                "quik_scales",
                torch.ones((n,), dtype=storage_dtype, device=device),
            )
            self.register_buffer(
                "quik_kept_weight",
                torch.zeros((n, kept_columns), dtype=storage_dtype, device=device),
            )
            self.register_buffer(
                "quik_perm",
                torch.arange(k, dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "quik_inv_perm",
                torch.arange(k, dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "quik_rows_sum",
                torch.zeros((n,), dtype=storage_dtype, device=device),
            )
            if bias:
                bias_width = bias_dtype if bias_dtype in _STORAGE_DTYPES else torch.float16
                self.register_buffer(
                    "bias", torch.zeros(n, dtype=bias_width, device=device)
                )
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """QUIK retains no decoded weight cache."""

    # ------------------------------------------------------------------ packing
    def pack(self, linear: nn.Module = None, *, quik_result=None, **kwargs):
        """Copy a :class:`QUIKQuantResult` payload into the module buffers."""

        del kwargs
        if quik_result is None:
            raise ValueError(
                "QUIKLinear.pack requires a `quik_result` from the QUIK quantizer."
            )
        if int(quik_result.bits) != int(self.bits):
            raise ValueError(
                f"QUIKLinear `{self.name}`: built for {self.bits}-bit codes but the "
                f"result is {quik_result.bits}-bit."
            )
        if int(quik_result.in_features) != self.in_features:
            raise ValueError(
                f"QUIKLinear `{self.name}`: in_features {self.in_features} != "
                f"result {quik_result.in_features}."
            )
        if int(quik_result.out_features) != self.out_features:
            raise ValueError(
                f"QUIKLinear `{self.name}`: out_features {self.out_features} != "
                f"result {quik_result.out_features}."
            )
        has_buffers = hasattr(self, "quik_qweight")
        if has_buffers and int(quik_result.kept_columns) != self.kept_columns:
            raise ValueError(
                f"QUIK: kept_columns {self.kept_columns} != result "
                f"{quik_result.kept_columns}."
            )
        if int(quik_result.activation_bits) != self.activation_bits:
            raise ValueError(
                "QUIKLinear: activation_bits does not match the result."
            )
        if quik_result.layout_version != self.layout_version:
            raise ValueError(
                    f"QUIKLinear `{self.name}`: layout_version {self.layout_version!r} != "
                    f"result {quik_result.layout_version!r}."
                )
        packed_codes = pack_codes(quik_result.codes, self.bits)
        validate_quik_tensors(
            packed_codes,
            quik_result.scales,
            quik_result.kept_weight,
            quik_result.perm,
            quik_result.inv_perm,
            quik_result.rows_sum,
            in_features=self.in_features,
            out_features=self.out_features,
            bits=self.bits,
            kept_columns=self.kept_columns,
        )
        if quik_result.scales.dtype not in _STORAGE_DTYPES:
            raise ValueError(
                    f"QUIKLinear `{self.name}`: unsupported storage dtype "
                    f"{quik_result.scales.dtype}."
                )
        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"QUIKLinear `{self.name}`: bias must have {self.out_features} entries."
                )
            if bias.dtype not in _STORAGE_DTYPES:
                raise ValueError(
                    f"QUIKLinear `{self.name}`: bias dtype must be float16/bfloat16/float32."
                )
            stored_bias = bias.detach().clone()
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError(f"QUIKLinear `{self.out_features}`: bias must be finite.")
        storage_dtype = quik_result.scales.dtype
        if has_buffers:
            if self.quik_scales.dtype != storage_dtype:
                raise ValueError(
                    f"QUIKLinear `{quik_result.bits}`: existing scales dtype "
                    f"{self.quik_scales.dtype} does not match result {storage_dtype}."
                )
            if stored_bias is not None and self.bias is None:
                raise ValueError(
                    "QUIKLinear: received a bias but was built without one."
                )
        else:
            self._allocate_buffers(
                bias=bias is not None,
                storage_dtype=storage_dtype,
                kept_columns=self.kept_columns,
                bias_dtype=None if stored_bias is None else stored_bias.dtype,
            )
        device = self.quik_qweight.device
        self.quik_qweight.data.copy_(packed_codes.to(device=device))
        self.quik_scales.data.copy_(quik_result.scales.to(device=device))
        self.quik_kept_weight.data.copy_(quik_result.kept_weight.to(device=device))
        self.quik_perm.data.copy_(quik_result.perm.to(device=device))
        self.quik_inv_perm.data.copy_(quik_result.inv_perm.to(device=device))
        self.quik_rows_sum.data.copy_(quik_result.rows_sum.to(device=device))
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
        super()._load_from_state_dict(*args, **kwargs)

    def _validate_loaded_state(self) -> None:
        self._packed_validated = False
        if self.checkpoint_payload_is_meta():
            return
        validate_quik_tensors(
            self.quik_qweight,
            self.quik_scales,
            self.quik_kept_weight,
            self.quik_perm,
            self.quik_inv_perm,
            self.quik_rows_sum,
            in_features=self.in_features,
            out_features=self.out_features,
            bits=self.bits,
            kept_columns=self.kept_columns,
        )
        bias = getattr(self, "bias", None)
        if bias is not None and not bool(torch.isfinite(bias).all()):
            raise ValueError(f"{type(self).__name__}({self.name}): bias must be finite.")
        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    # ------------------------------------------------------------------ decode
    def dequantize_weight(self, dtype: Optional[torch.dtype]=None) -> torch.Tensor:
        target = torch.float32 if dtype is None else dtype
        decoded = decode_quik_weight(
            self.quik_qweight,
            self.quik_scales,
            self.quik_kept_weight,
            self.quik_perm,
            self.quik_inv_perm,
            in_features=self.in_features,
            out_features=self.out_features,
            bits=self.bits,
        )
        return decoded.to(dtype=target)

    def _decoded_rows(self, start: int, stop: int) -> torch.Tensor:
        return decode_quik_rows(
            self.quik_qweight,
            self.quik_scales,
            self.quik_kept_weight,
            self.quik_perm,
            self.quik_inv_perm,
            start=start,
            stop=stop,
            in_features=self.in_features,
            out_features=self.out_features,
            bits=self.bits,
            dtype=torch.float32,
        )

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
        flat = x.reshape(rows, self.in_features)
        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        perm = self.quik_perm.to(torch.long)
        low_columns = self.in_features - self.kept_columns

        if self.activation_bits == 16:
            flat32 = flat.to(torch.float32)

            def tile_output(start: int, stop: int) -> torch.Tensor:
                weight = self._decoded_rows(start, stop)
                y = torch.nn.functional.linear(flat32, weight)
                del weight
                if self.bias is not None:
                    y = y + self.bias[start:stop].to(torch.float32)
                return y

            if self.out_features <= rows_per_tile:
                with fp32_epilogue_context(x.device.type):
                    out = tile_output(0, self.out_features)
                return out.reshape(*x.shape[:-1], self.out_features).to(dtype)

            out = torch.empty((rows, self.out_features), dtype=dtype, device=x.device)
            with fp32_epilogue_context(x.device.type):
                for start in range(0, self.out_features, rows_per_tile):
                    stop = min(start + rows_per_tile, self.out_features)
                    y = tile_output(start, stop)
                    out[:, start:stop].copy_(y)
                    del y
            return out.reshape(*x.shape[:-1], self.out_features)

        # W4A4 path: quantize the low-bit activations per token and correct
        # their offset with the stored static row sum.
        low_indices = perm[:low_columns].to(flat.device)
        kept_indices = perm[low_columns:].to(flat.device)
        x_low = flat.to(torch.float16).index_select(1, low_indices)
        x_kept = flat.to(torch.float32).index_select(1, kept_indices)
        u = m = d32 = None
        if low_columns:
            min_v = x_low.amin(dim=1)
            max_v = x_low.amax(dim=1)
            d = ((max_v - min_v) / 15.0).clamp_min(1e-6).to(torch.float16)
            u = torch.round((x_low - min_v.unsqueeze(1)) / d.unsqueeze(1)).clamp(0, 15) - 8
            u = u.to(torch.float32)
            m = min_v.to(torch.float32)
            d32 = d.to(torch.float32)
        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.out_features))

        def tile_output_a4(start: int, stop: int) -> torch.Tensor:
            y = torch.zeros((rows, stop - start), dtype=torch.float32, device=x.device)
            if low_columns:
                low_codes = unpack_codes(
                    self.quik_qweight[start:stop],
                    stop - start,
                    low_columns,
                    self.bits,
                ).to(torch.float32)
                dot = u @ low_codes.t()
                y = dot * (
                    d32.unsqueeze(1)
                    * self.quik_scales[start:stop].to(torch.float32).unsqueeze(0)
                )
                y = y + (
                    m + 8.0 * d32
                ).unsqueeze(1) * self.quik_rows_sum[start:stop].to(torch.float32).unsqueeze(0)
            if self.kept_columns:
                kept_weight = self.quik_kept_weight[start:stop].to(torch.float32)
                y = y + x_kept @ kept_weight.t()
            if self.bias is not None:
                y = y + self.bias[start:stop].to(torch.float32)
            return y

        out = torch.empty((rows, self.out_features), dtype=dtype, device=x.device)
        with fp32_epilogue_context(x.device.type):
            for start in range(0, self.out_features, rows_per_tile):
                stop = min(start + rows_per_tile, self.out_features)
                y = tile_output_a4(start, stop)
                out[:, start:stop].copy_(y)
                del y
        return out.reshape(*x.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, kept_columns={self.kept_columns}, "
            f"activation_bits={self.activation_bits}, "
            f"bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["QUIKLinear"]
