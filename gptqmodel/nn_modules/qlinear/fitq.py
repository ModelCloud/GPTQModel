# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FITQ linear layer: a ``packed`` FITQ record (FORMAT.md §5.1) per module.

Buffers (all integer, so no loader dtype cast can round them):

* ``fitq_streams`` ``[(N/16)*(K/16), W]`` int32 - tile streams, row-major tile order
* ``fitq_s_row``   ``[N]`` int16 - fp16 bit patterns of the row scales
* ``fitq_sign_in`` ``[ceil(K/32)]`` int32 - input sign bits (§5.5)
* ``fitq_sign_out`` ``[ceil(N/32)]`` int32 - output sign bits
* ``fitq_meta``    ``[4]`` int32 - code index, ``rot_in``, ``rot_out``, fp32 bits of ``unit``

``y = R_out^-1( W~ R_in(x) ) + b`` (§7.2). The Torch path decodes ``W~``
one bounded tile-row range at a time inside the forward and keeps no decoded
weight; the native path (``gptqmodel_ext/fitq``) decodes tiles inside the
GEMM/GEMV.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization import fitq_codec as codec
from ...quantization.config import fitq_code_name
from ...quantization.fitq import MAX_ROT_IN, MAX_ROT_OUT
from ...utils.arch import cuda_capability
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import fitq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context
from ._pack_validation import validate_pack_tensor
from ._runtime_cache import tensor_cache_key


CODE_ORDER = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")


def _f32_bits(value: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


def _bits_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<i", int(bits)))[0]


def _validate_fitq_row_scales(s_row: torch.Tensor, *, context: str) -> None:
    valid = torch.isfinite(s_row) & (s_row >= 0)
    if not bool(valid.all()):
        index = int((~valid).nonzero()[0].item())
        raise ValueError(
            f"{context}: buffer `fitq_s_row` must contain "
            f"finite non-negative fp16 row scales (first invalid at index {index})."
        )


def _validate_fitq_sign_padding(
    sign_in: torch.Tensor,
    sign_out: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    context: str,
) -> None:
    for name, bits, width in (
        ("fitq_sign_in", sign_in, in_features),
        ("fitq_sign_out", sign_out, out_features),
    ):
        if bits.device.type == "meta" or bits.numel() == 0:
            continue
        remainder = width % 32
        if remainder == 0:
            continue
        mask = (0xFFFFFFFF << remainder) & 0xFFFFFFFF
        last = int(bits[-1]) & 0xFFFFFFFF
        if last & mask:
            raise ValueError(
                f"{context}: buffer `{name}` has nonzero padding bits."
            )


def _validate_fitq_streams_and_decode(
    streams: torch.Tensor,
    s_row: torch.Tensor,
    *,
    code,
    unit: float,
    out_features: int,
    in_features: int,
    context: str,
) -> None:
    if streams.device.type == "meta" or s_row.device.type == "meta":
        return
    if streams.numel() == 0 or s_row.numel() == 0:
        return
    pad_ok = codec.check_pad_bits(code, streams, codec.TILE_VALUES)
    if not bool(pad_ok.all()):
        raise ValueError(
            f"{context}: buffer `fitq_streams` has nonzero pad bits."
        )
    q_max = int(code.q_max)
    centre = float(code.centre)
    max_step = max(abs(centre), abs(q_max - centre))
    max_row_scale = float(s_row.to(torch.float32).amax().item())
    safe_limit = float(torch.finfo(torch.float32).max) * (1.0 - 2.0**-20)
    unit_bound = max_step * unit
    bound = unit_bound * max_row_scale
    # `ring_values` multiplies by `unit` before applying the row scale, so
    # a large finite unit can overflow FP32 even when the row scale hides
    # the product (for example, a zero row scale).
    need_range = (
        not math.isfinite(unit_bound)
        or unit_bound > safe_limit
        or not math.isfinite(bound)
        or bound > safe_limit
    )
    check_reserved = bool(code.split)
    if not need_range and not check_reserved:
        return
    tile_cols = in_features // codec.TILE
    budget = max(
        codec.TILE,
        ((1 << 20) // max(1, in_features) // codec.TILE) * codec.TILE,
    )
    row_chunk = min(out_features, budget)
    for start in range(0, out_features, row_chunk):
        end = min(out_features, start + row_chunk)
        first = (start // codec.TILE) * tile_cols
        last = (end // codec.TILE) * tile_cols
        q = codec.decode_packed_q(
            streams[first:last], code, end - start, in_features
        )
        if check_reserved:
            invalid = q > q_max
            if bool(invalid.any()):
                tile = int(invalid.nonzero()[0][0].item())
                raise ValueError(
                    f"{context}: buffer `fitq_streams` stores "
                    f"reserved value above {q_max} (first at tile {tile})."
                )
        if need_range:
            scales = s_row[start:end].to(device=q.device).reshape(-1, 1)
            weights = codec.ring_values(q, code, unit, scales)
            if not bool(torch.isfinite(weights).all()):
                raise ValueError(
                    f"{context}: packed weights decode to "
                    "non-finite values."
                )


class FITQLinear(WeightOnlyQuantLinear):
    """FITQ linear with the portable Torch decode (bounded tile rows, no cache)."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = ("bias",)
    CHECKPOINT_REQUIRED_BUFFERS = (
        "fitq_streams",
        "fitq_s_row",
        "fitq_sign_in",
        "fitq_sign_out",
        "fitq_meta",
        "bias",
    )

    SUPPORTS_BACKENDS = [BACKEND.FITQ_TORCH]
    SUPPORTS_METHODS = [METHOD.FITQ]
    SUPPORTS_FORMATS = {FORMAT.FITQ: 100}
    SUPPORTS_BITS = [2, 2.5, 3, 3.5, 4, 5, 6]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = "FITQ decodes tiles outside the compiled graph."
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [16]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [16]
    SUPPORTS_DEVICES = [DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.MPS]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]

    REQUIRES_FORMAT_V2 = False
    QUANT_TYPE = "fitq"
    # At most 2^22 FP32 values (~16 MiB) of decoded weight per tile.
    DECODE_TILE_VALUES = 1 << 22

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return fitq_tensor_rules(module_config)

    def __init__(
        self,
        bits: Any,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.FITQ_TORCH,
        name: Optional[str] = None,
        **kwargs,
    ):
        self.fitq_code = fitq_code_name(bits)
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
        self.code = codec.get_code(self.fitq_code)
        if register_buffers:
            self._allocate_buffers(bias=bias)
        elif not bias:
            self.bias = None

    # ------------------------------------------------------------------ buffers
    def _allocate_buffers(self, *, bias: bool) -> None:
        n, k = self.out_features, self.in_features
        tiles = (n // codec.TILE) * (k // codec.TILE)
        device = torch.get_default_device()
        with torch.inference_mode(False):
            self.register_buffer("fitq_streams", torch.zeros((tiles, self.code.W), dtype=torch.int32, device=device))
            self.register_buffer("fitq_s_row", torch.zeros(n, dtype=torch.int16, device=device))
            self.register_buffer("fitq_sign_in", torch.zeros(-(-k // 32), dtype=torch.int32, device=device))
            self.register_buffer("fitq_sign_out", torch.zeros(-(-n // 32), dtype=torch.int32, device=device))
            meta = torch.tensor(
                [CODE_ORDER.index(self.fitq_code), 1, 1, _f32_bits(self.code.default_unit)],
                dtype=torch.int32,
                device=device,
            )
            self.register_buffer("fitq_meta", meta)
            if bias:
                self.register_buffer("bias", torch.zeros(n, dtype=torch.float32, device=device))
            else:
                self.bias = None

    def _host_meta(self):
        """``(code_index, rot_in, rot_out, unit)`` read from ``fitq_meta`` once.

        Reading the buffer per forward costs a device sync per field; the
        cache key is the buffer's in-place version and storage, so a state-dict
        load or ``pack()`` (both write in place) refreshes it.
        """

        meta = self.fitq_meta
        key = tensor_cache_key(meta)
        cached = getattr(self, "_meta_cache", None)
        if cached is None or cached[0] != key:
            code_index, rot_in, rot_out, unit_bits = (int(v) for v in meta.tolist())
            unit = _bits_f32(unit_bits)
            self._validate_meta_fields(code_index, rot_in, rot_out, unit)
            cached = (key, (code_index, rot_in, rot_out, unit))
            self._meta_cache = cached
        return cached[1]

    @property
    def rot_in(self) -> int:
        return self._host_meta()[1]

    @property
    def rot_out(self) -> int:
        return self._host_meta()[2]

    @property
    def unit(self) -> float:
        return self._host_meta()[3]

    def s_row_f16(self) -> torch.Tensor:
        return self.fitq_s_row.view(torch.float16)

    def clear_weight_cache(self) -> None:
        """Drop the host-side metadata and sign caches.

        The packed tiles are decoded inside ``forward``; FITQ keeps no decoded
        weight matrix. This stays part of the shared explicit-clear contract
        for inference tensors, whose in-place writes do not bump ``_version``.
        """

        self.__dict__.pop("_meta_cache", None)
        self.__dict__.pop("_signs_cache", None)

    def _apply(self, fn, recurse=True):
        self.clear_weight_cache()
        return super()._apply(fn, recurse=recurse)

    # ------------------------------------------------------------------ packing
    def pack(self, linear: nn.Module = None, *, fitq_result=None, **kwargs):
        """Copy a :class:`~gptqmodel.quantization.fitq.FITQQuantResult` into the buffers."""

        del kwargs
        if fitq_result is None:
            raise ValueError("FITQLinear.pack requires a `fitq_result` from the FITQ quantizer.")
        if fitq_result.code != self.fitq_code:
            raise ValueError(
                f"FITQLinear `{self.name}`: built for `{self.fitq_code}` but the result is `{fitq_result.code}`."
            )
        context = f"{type(self).__name__} `{self.name}`"
        tiles = (self.out_features // codec.TILE) * (self.in_features // codec.TILE)
        validate_pack_tensor(
            fitq_result.streams,
            context=context,
            field="fitq_streams",
            shape=(tiles, self.code.W),
            dtype=torch.int32,
        )
        validate_pack_tensor(
            fitq_result.s_row,
            context=context,
            field="fitq_s_row",
            shape=(self.out_features,),
            dtype=torch.float16,
        )
        validate_pack_tensor(
            fitq_result.sign_in,
            context=context,
            field="fitq_sign_in",
            shape=(-(-self.in_features // 32),),
            dtype=torch.int32,
        )
        validate_pack_tensor(
            fitq_result.sign_out,
            context=context,
            field="fitq_sign_out",
            shape=(-(-self.out_features // 32),),
            dtype=torch.int32,
        )
        if isinstance(fitq_result.rot_in, bool) or not isinstance(fitq_result.rot_in, int):
            raise ValueError(f"{context}: rot_in must be an integer.")
        if isinstance(fitq_result.rot_out, bool) or not isinstance(fitq_result.rot_out, int):
            raise ValueError(f"{context}: rot_out must be an integer.")
        if isinstance(fitq_result.unit, bool) or not isinstance(
            fitq_result.unit, (int, float)
        ):
            raise ValueError(f"{context}: unit must be a number.")
        try:
            unit_bits = _f32_bits(float(fitq_result.unit))
        except (OverflowError, struct.error) as error:
            raise ValueError(f"{context}: unit must be positive and finite in float32.") from error
        unit = _bits_f32(unit_bits)
        code_index = CODE_ORDER.index(self.fitq_code)
        self._validate_meta_fields(code_index, fitq_result.rot_in, fitq_result.rot_out, unit)
        _validate_fitq_row_scales(fitq_result.s_row, context=context)
        _validate_fitq_sign_padding(
            fitq_result.sign_in,
            fitq_result.sign_out,
            in_features=self.in_features,
            out_features=self.out_features,
            context=context,
        )
        _validate_fitq_streams_and_decode(
            fitq_result.streams,
            fitq_result.s_row,
            code=self.code,
            unit=unit,
            out_features=self.out_features,
            in_features=self.in_features,
            context=context,
        )

        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if hasattr(self, "fitq_streams") and getattr(self, "bias", None) is None:
                raise ValueError(f"{context}: received a bias but was built without one.")
            if not isinstance(bias, torch.Tensor):
                raise ValueError(f"{context}: bias must be a torch.Tensor.")
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"{context}: bias must have shape {(self.out_features,)}, "
                    f"got {tuple(bias.shape)}."
                )
            source = bias.detach().to(device="cpu")
            stored_bias = source.to(dtype=torch.float32)
            if not torch.equal(stored_bias.to(torch.float64), source.to(torch.float64)):
                raise ValueError(
                    f"{context}: bias values cannot be stored exactly as float32."
                )
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError(f"{context}: bias must be finite.")
        allocate = not hasattr(self, "fitq_streams")
        device = torch.get_default_device() if allocate else self.fitq_streams.device
        streams = fitq_result.streams.to(device=device)
        s_row = fitq_result.s_row.to(device=device).view(torch.int16)
        sign_in = fitq_result.sign_in.to(device=device)
        sign_out = fitq_result.sign_out.to(device=device)
        meta = torch.tensor(
            [code_index, fitq_result.rot_in, fitq_result.rot_out, unit_bits],
            dtype=torch.int32,
            device=device,
        )
        if stored_bias is not None:
            stored_bias = stored_bias.to(device=device)
        if allocate:
            self._allocate_buffers(bias=bias is not None)
        self.fitq_streams.data.copy_(streams)
        self.fitq_s_row.data.copy_(s_row)
        self.fitq_sign_in.data.copy_(sign_in)
        self.fitq_sign_out.data.copy_(sign_out)
        self.fitq_meta.data.copy_(meta)
        if stored_bias is not None:
            self.bias.data.copy_(stored_bias)
        self.clear_weight_cache()

    # ------------------------------------------------------------------ decode
    def validate_meta(self) -> None:
        self._host_meta()

    def _validate_loaded_state(self) -> None:
        context = f"{type(self).__name__} `{self.name}`"
        tiles = (self.out_features // codec.TILE) * (self.in_features // codec.TILE)
        expected = {
            "fitq_streams": ((tiles, self.code.W), torch.int32),
            "fitq_s_row": ((self.out_features,), torch.int16),
            "fitq_sign_in": ((-(-self.in_features // 32),), torch.int32),
            "fitq_sign_out": ((-(-self.out_features // 32),), torch.int32),
            "fitq_meta": ((4,), torch.int32),
        }
        for name, (shape, dtype) in expected.items():
            tensor = getattr(self, name, None)
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"{context}: missing buffer `{name}`.")
            if tuple(tensor.shape) != shape or tensor.dtype != dtype:
                raise ValueError(
                    f"{context}: buffer `{name}` must be "
                    f"{dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}."
                )
        s_row = self.s_row_f16()
        _validate_fitq_row_scales(s_row, context=context)
        bias = getattr(self, "bias", None)
        if bias is not None and bias.device.type != "meta":
            if not bool(torch.isfinite(bias).all()):
                raise ValueError(f"{context}: bias must be finite.")
        _validate_fitq_sign_padding(
            self.fitq_sign_in,
            self.fitq_sign_out,
            in_features=self.in_features,
            out_features=self.out_features,
            context=context,
        )
        _validate_fitq_streams_and_decode(
            self.fitq_streams,
            s_row,
            code=self.code,
            unit=self.unit,
            out_features=self.out_features,
            in_features=self.in_features,
            context=context,
        )

    def post_init(self, **kwargs):
        self._validate_loaded_state()
        self.validate_meta()
        super().post_init(**kwargs)

    def _validate_meta_fields(self, code_index: int, rot_in: int, rot_out: int, unit: float) -> None:
        if not 0 <= code_index < len(CODE_ORDER):
            raise ValueError(f"FITQLinear `{self.name}`: invalid checkpoint code index {code_index}.")
        if not math.isfinite(unit) or unit <= 0:
            raise ValueError(f"FITQLinear `{self.name}`: unit must be positive and finite, got {unit}.")
        if CODE_ORDER[code_index] != self.fitq_code:
            raise ValueError(
                f"FITQLinear `{self.name}`: checkpoint code `{CODE_ORDER[code_index]}` != config `{self.fitq_code}`."
            )
        for side, block, width, max_block in (
            ("rot_in", rot_in, self.in_features, MAX_ROT_IN),
            ("rot_out", rot_out, self.out_features, MAX_ROT_OUT),
        ):
            if block < 1 or block & (block - 1) or width % block:
                raise ValueError(f"FITQLinear `{self.name}`: {side}={block} must be a power of two dividing {width}.")
            if block > max_block:
                raise ValueError(
                    f"FITQLinear `{self.name}`: {side} rotation block {block} exceeds {max_block}."
                )

    def signs(self, side: str) -> Optional[torch.Tensor]:
        """Unpacked ±1 sign vector of one side (None when that side is not rotated), cached."""

        block = self.rot_in if side == "in" else self.rot_out
        if block == 1:
            return None
        bits = self.fitq_sign_in if side == "in" else self.fitq_sign_out
        width = self.in_features if side == "in" else self.out_features
        cache = self.__dict__.setdefault("_signs_cache", {})
        key = tensor_cache_key(bits)
        hit = cache.get(side)
        if hit is None or hit[0] != key:
            hit = (key, codec.unpack_signs(bits, width))
            cache[side] = hit
        return hit[1]

    def dequantize_rotated(self) -> torch.Tensor:
        """``W~`` ``[N, K]`` fp32 exactly per §6.7."""

        return codec.dequantize_rotated(
            self.fitq_streams, self.code, self.unit, self.s_row_f16(), self.out_features, self.in_features
        )

    def dequantize_weight(self) -> torch.Tensor:
        """Original-basis weight ``W`` ``[N, K]`` (fp32)."""

        rotated = self.dequantize_rotated()
        device = rotated.device
        sign_in = self.signs("in")
        sign_out = self.signs("out")
        return codec.from_rotated_basis(
            rotated,
            None if sign_in is None else sign_in.to(device),
            self.rot_in,
            None if sign_out is None else sign_out.to(device),
            self.rot_out,
        )

    def _rotated_rows(self, row_start: int, row_end: int) -> torch.Tensor:
        """Decode ``W~[row_start:row_end]`` on demand; nothing is retained."""

        return codec.dequantize_rotated_rows(
            self.fitq_streams,
            self.code,
            self.unit,
            self.s_row_f16(),
            self.out_features,
            self.in_features,
            row_start,
            row_end,
        )

    def _linear_rotated(self, xr: torch.Tensor) -> torch.Tensor:
        """Rotated-basis GEMM over bounded row tiles.

        Decoding the whole ``W~`` once and reusing it would retain a dense FP32
        weight for the module's lifetime, which the storage contract forbids.
        Tile rows are independent: every output column is the same FP32
        reduction over ``K``, so the tiled product matches the full one while
        only one tile is resident.
        """

        rows_per_tile = max(codec.TILE, self.DECODE_TILE_VALUES // self.in_features)
        tile_rows = (rows_per_tile // codec.TILE) * codec.TILE
        if self.out_features <= tile_rows:
            return torch.nn.functional.linear(xr, self._rotated_rows(0, self.out_features))
        if torch.is_grad_enabled() and xr.requires_grad:
            outputs = []
            for start in range(0, self.out_features, tile_rows):
                end = min(start + tile_rows, self.out_features)
                weight = self._rotated_rows(start, end)
                outputs.append(torch.nn.functional.linear(xr, weight))
                del weight
            return torch.cat(outputs, dim=-1)

        # Write each rounded tile straight into the visible output instead of
        # retaining every tile until ``torch.cat`` duplicates the full output.
        first_end = min(tile_rows, self.out_features)
        weight = self._rotated_rows(0, first_end)
        first = torch.nn.functional.linear(xr, weight)
        del weight
        output = torch.empty((*xr.shape[:-1], self.out_features), dtype=first.dtype, device=first.device)
        output[..., :first_end].copy_(first)
        del first
        for start in range(first_end, self.out_features, tile_rows):
            end = min(start + tile_rows, self.out_features)
            weight = self._rotated_rows(start, end)
            tile = torch.nn.functional.linear(xr, weight)
            output[..., start:end].copy_(tile)
            del weight, tile
        return output

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)
        dtype = x.dtype
        with fp32_epilogue_context(x.device.type):
            sign_in = self.signs("in")
            sign_out = self.signs("out")
            sign_in = None if sign_in is None else sign_in.to(x.device)
            sign_out = None if sign_out is None else sign_out.to(x.device)
            if self.rot_in == 1:
                xr = x.to(torch.float32)
            else:
                # Own one contiguous FP32 copy, then fold the sign multiply
                # into it before the butterfly instead of materializing a
                # second full-size activation tensor.
                xr = torch.empty(x.shape, dtype=torch.float32, device=x.device)
                xr.copy_(x)
                if torch.is_grad_enabled() and (
                    x.requires_grad or (sign_in is not None and sign_in.requires_grad)
                ):
                    xr = codec.rotate(xr, sign_in, self.rot_in)
                else:
                    xr = codec._rotate_owned(xr, sign_in, self.rot_in)
            del sign_in
            y = self._linear_rotated(xr)
            del xr
            if self.rot_out == 1:
                pass
            elif torch.is_grad_enabled() and (
                y.requires_grad or (sign_out is not None and sign_out.requires_grad)
            ):
                y = codec.unrotate(y, sign_out, self.rot_out)
            else:
                y = codec._unrotate_owned(y, sign_out, self.rot_out)
            del sign_out
            if self.bias is not None:
                if torch.is_grad_enabled() and (y.requires_grad or self.bias.requires_grad):
                    y = y + self.bias.float()
                else:
                    y.add_(self.bias.float())
        if self.adapter is not None:
            y = self.adapter.apply(x=x, out=y)
        return y.to(dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, code={self.fitq_code}, "
            f"bias={getattr(self, 'bias', None) is not None}"
        )

    @classmethod
    def _validate(
        cls,
        bits: Any = 3,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = True,
        pack_dtype: torch.dtype = None,
        dtype: Optional[torch.dtype] = None,
        dynamic: Optional[Dict[str, Any]] = None,
        in_features: int = None,
        out_features: int = None,
        device: Optional[DEVICE | torch.device] = None,
        trainable: Optional[bool] = None,
        adapter=None,
    ):
        del group_size, desc_act, sym, dynamic
        ok, err = cls._validate_shared(
            pack_dtype=pack_dtype, dtype=dtype, device=device, trainable=trainable, adapter=adapter
        )
        if not ok:
            return ok, err
        try:
            fitq_code_name(bits)
        except ValueError as exc:
            return False, NotImplementedError(str(exc))
        for label, value in (("in_features", in_features), ("out_features", out_features)):
            if value is not None and int(value) % 16:
                return False, NotImplementedError(f"{cls}: {label}={value} is not a multiple of 16.")
        return True, None


class FITQCpuLinear(FITQLinear):
    """FITQ linear decoded by the native CPU extension (``gptqmodel_fitq_cpu``).

    The decode op fills one bounded FP32 tile-row block at a time and BLAS
    multiplies it, so the module never retains a decoded weight matrix. It
    reproduces :meth:`FITQLinear._rotated_rows` bit for bit and falls back to
    the portable Torch decode when the extension cannot be built.
    """

    SUPPORTS_BACKENDS = [BACKEND.FITQ_CPU]
    SUPPORTS_METHODS = [METHOD.FITQ]
    SUPPORTS_FORMATS = {FORMAT.FITQ: 105}
    SUPPORTS_BITS = [2, 2.5, 3, 3.5, 4, 5, 6]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = "FITQ CPU decode is an opaque torch.ops call."
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [16]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [16]
    SUPPORTS_DEVICES = [DEVICE.CPU]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
    QUANT_TYPE = "fitq_cpu"

    def __init__(self, *args, backend: BACKEND = BACKEND.FITQ_CPU, **kwargs):
        super().__init__(*args, backend=backend, **kwargs)

    def _cpu_decode_ops(self):
        from ...utils import fitq_cpu

        return fitq_cpu.cpu_ops()

    def _rotated_rows(self, row_start: int, row_end: int) -> torch.Tensor:
        """Decode ``W~[row_start:row_end]`` with the native CPU op."""

        ops = self._cpu_decode_ops()
        if ops is None:
            return super()._rotated_rows(row_start, row_end)
        code = self.code
        family = 0 if not code.split else (1 if code.is_q2 else 2)
        return ops.dequant_rows(
            self.fitq_streams,
            self.s_row_f16(),
            code.L,
            code.trellis_kS,
            family,
            code.sc,
            code.delta,
            code.f_bits,
            code.centre,
            self.unit,
            self.out_features,
            self.in_features,
            row_start,
            row_end,
        )


GEMV_MAX_TOKENS = 8
# Fused decode + tensor-core GEMM up to this many tokens for fp16/bf16
# activations; above it the decoded matrix is amortized over enough token tiles
# that dequant + vendor GEMM wins (measured on RTX 4090 and Radeon AI PRO R9700).
# FP32 activations skip the tensor-core path and use the fp32 prefill GEMM.
MMA_MAX_TOKENS = 64


def _chunk(width: int, block: int) -> int:
    """Rotation block, or for an unrotated side the largest power of two <= 1024 dividing ``width``."""

    if block > 1:
        return block
    return min(width & -width, 1024)


class FITQCudaLinear(FITQLinear):
    """FITQ linear with native CUDA / ROCm RDNA4 kernels (``gptqmodel_ext/fitq``).

    Up to 8 tokens use a register-decode GEMV with fp32 FMA. Up to 64 tokens
    use a fused tile-decode + tensor-core GEMM in the activation dtype
    (``mma.sync`` on NVIDIA, WMMA on RDNA4): fp16 activations use fp16 tensor
    cores and bf16 activations use bf16. Neither path materializes the weight.
    Larger FP16/BF16 batches stage exact centered codes in the activation
    dtype and run a vendor GEMM with FP32 output. FP32 batches decode scaled
    weights to FP32 for GEMM. The native epilogue scales code products and
    handles inverse output rotation, bias and the final cast.
    """

    SUPPORTS_BACKENDS = [BACKEND.FITQ_CUDA]
    SUPPORTS_METHODS = [METHOD.FITQ]
    # AUTO prefers the native kernels on CUDA/ROCm: on Granite-3.1-1B-A400M t3
    # (RTX 4090) decode is 21.7 vs 3.4 tok/s, 2048-token prefill 170 vs 1036 ms
    # and peak memory 1.0 vs 5.8 GiB against FITQLinear. ``forward`` falls back
    # to the Torch path when the extension cannot be built.
    SUPPORTS_FORMATS = {FORMAT.FITQ: 110}
    SUPPORTS_BITS = [2, 2.5, 3, 3.5, 4, 5, 6]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = "FITQ native kernels are opaque torch.ops calls."
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [16]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [16]
    SUPPORTS_DEVICES = [DEVICE.CUDA, DEVICE.ROCM]
    SUPPORTS_PLATFORM = [PLATFORM.LINUX]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
    QUANT_TYPE = "fitq_cuda"

    def __init__(self, *args, backend: BACKEND = BACKEND.FITQ_CUDA, **kwargs):
        super().__init__(*args, backend=backend, **kwargs)
        self._native_state = None

    def clear_weight_cache(self) -> None:
        super().clear_weight_cache()
        self._native_state = None

    def _apply(self, fn, recurse=True):
        self._native_state = None
        return super()._apply(fn, recurse=recurse)

    def _state(self):
        if self._native_state is None or self._native_state["device"] != self.fitq_streams.device:
            self.validate_meta()
            code = self.code
            centre_int = float(int(code.centre))
            family = 0 if not code.split else (1 if code.is_q2 else 2)
            bias = None
            if getattr(self, "bias", None) is not None:
                bias = self.bias.detach().to(torch.float32).contiguous()
            self._native_state = {
                "device": self.fitq_streams.device,
                "code_args": (
                    family, code.L, code.trellis_kS, code.W, code.coarse_words(codec.TILE_VALUES),
                    code.f_bits, code.sc, code.delta,
                ),
                "centre_int": centre_int,
                "centre_frac": code.centre - centre_int,
                "s_row": self.fitq_s_row.view(torch.float16).contiguous(),
                "streams": self.fitq_streams.contiguous(),
                "chunk_in": _chunk(self.in_features, self.rot_in),
                "chunk_out": _chunk(self.out_features, self.rot_out),
                "bias": bias,
                "unit": self.unit,
                "rot_in": self.rot_in,
                "rot_out": self.rot_out,
                "sign_in": self.fitq_sign_in.contiguous(),
                "sign_out": self.fitq_sign_out.contiguous(),
                "splits": None,
            }
        return self._native_state

    def _splits(self, state, device, rows: int) -> int:
        cache = state.setdefault("splits_by_rows", {})
        splits = cache.get(rows)
        if splits is None:
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            row_blocks = -(-(self.out_features // codec.TILE) // 4)
            tiles_k = self.in_features // codec.TILE
            capability = cuda_capability(device)
            if capability == (12, 1):
                # GB10: 48 SMs, ~273 GB/s and 24 MiB L2. A single K split leaves
                # only one in-flight stream prefetch per warp, so a DRAM-bound
                # decode runs at ~60 GB/s. Target 32 K tiles per split for 1-2
                # rows; from 4 rows up the fp32 activation slice is re-read per
                # row, so target 16 tiles. Also keep >= 8 blocks per SM in
                # flight (measured 3-4x on 8192x8192 M=1).
                target_tiles = 32 if rows <= 2 else 16
                splits = max(1, -(-tiles_k // target_tiles))
                splits = max(splits, -(-(8 * sms) // row_blocks))
                splits = min(splits, 32)
            else:
                want = max(1, (2 * sms + row_blocks - 1) // row_blocks)
                # Keep at least 4 tiles per warp so the prefetch has work to hide.
                splits = max(1, min(want, tiles_k // 4 or 1))
            # The block's activation slice (rows x tiles x 16 fp32) must fit 48 KiB.
            max_tiles = max(1, (48 * 1024) // (rows * codec.TILE * 4))
            splits = max(splits, -(-tiles_k // max_tiles))
            cache[rows] = splits
        return splits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)
        st = self._native_state
        if st is None or st["device"] != x.device or "ops" not in st:
            if x.device.type != "cuda" or self.adapter is not None or x.device != self.fitq_streams.device:
                return super().forward(x)
            from ...utils.fitq import native_ops

            ops = native_ops(x.device)
            if ops is None:
                return super().forward(x)
            st = self._state()
            st["ops"] = ops.forward
            st["head"] = (st["streams"], st["s_row"], st["sign_in"], st["sign_out"], st["bias"], self.out_features)
            st["tail"] = (
                *st["code_args"],
                float(self.code.centre),
                st["centre_int"],
                st["unit"],
                st["chunk_in"],
                st["chunk_out"],
                st["rot_in"] > 1,
                st["rot_out"] > 1,
            )
        rows = x.numel() // self.in_features
        if rows <= GEMV_MAX_TOKENS:
            splits = st.setdefault("splits_by_rows", {}).get(rows) or self._splits(st, x.device, rows)
        else:
            splits = 1
        return st["ops"](x, *st["head"], *st["tail"], splits, GEMV_MAX_TOKENS, MMA_MAX_TOKENS)
