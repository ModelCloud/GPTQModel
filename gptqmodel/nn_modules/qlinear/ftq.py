# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed PyTorch inference and Safetensors interchange for FTQ v1 linear weights."""

import functools
import json
import math
import struct
from collections.abc import Sequence
from pathlib import Path

import torch
from datashoal import SafeTensors
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.conv1d import Conv1D

from ...models._const import DEVICE, PLATFORM
from ...quantization.config import FORMAT, METHOD, METHOD_SUPPORTED_BITS, normalize_ftq_bits
from ...quantization.fitq_codec import hadamard_blocks
from ...quantization.ftq import (
    _builtin_lut,
    _decode_tiles,
    _emission_table,
    _encode_tiles,
    _rate_layout,
    _resolve_fine_delta,
)
from ...utils.backend import BACKEND
from ...weight_loader import safe_open
from ..forward_dtype_lock import ForwardDtypeLockMixin, require_no_forward
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import TensorRule
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


_ROT_IN, _ROT_OUT, _VAR_RATE, _CUSTOM_LUT = 1, 2, 4, 8
_BANDS_PER_CHUNK = 8
_ENCODE_BATCH = 1024
_ENCODE_CHUNK_BYTES = 8 * 1024 * 1024
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MIN_FP32_SUBNORMAL = 2.0**-149


def _align(value: int, block: int) -> int:
    return (value + block - 1) // block * block


def _check_tensor(tensor, shape, dtype, name):
    if not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype:
        raise ValueError(f"FTQ {name} must have shape {shape} and dtype {dtype}")


def _validate_scales(scales: torch.Tensor, *, prefix: str = "FTQ") -> None:
    if scales.device.type == "meta":
        return
    if not torch.isfinite(scales).all() or (scales < 0).any():
        raise ValueError(f"{prefix} scales must be finite and nonnegative")


def _parse_row_bands(row_meta: torch.Tensor, padded_cols: int) -> tuple[tuple[tuple[int, int, int, float], ...], int]:
    bands = []
    offset = 0
    for start, delta, rate, reserved in struct.iter_unpack("<QfH2s", bytes(row_meta.cpu().flatten().tolist())):
        _rate_layout(rate)
        if start != offset or reserved != b"\x00\x00" or not math.isfinite(delta) or delta < 0:
            raise ValueError("Invalid FTQ row_meta record")
        offset += padded_cols // 16 * 4 * rate
        bands.append((start, offset, rate, _resolve_fine_delta(rate, delta)))
    return tuple(bands), offset


def _signs(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(8, device=packed.device)
    return (1 - 2 * ((packed[:, None].long() >> shifts) & 1)).flatten().float()


def _native_backend(device: torch.device, backend: str):
    if backend != "torch" and device.type == "cuda" and torch.version.hip is None:
        try:
            from ...quantization import ftq_gb10
        except ImportError:
            pass
        else:
            if ftq_gb10.supported(device):
                return ftq_gb10
    if backend == "gb10":
        raise ValueError("The FTQ gb10 backend requires NVIDIA GB10 and Triton")
    return None


def _validate_backend(backend: str) -> None:
    if backend not in ("auto", "torch", "gb10"):
        raise ValueError("FTQ backend must be auto, torch or gb10")


def _validate_reconstructed_finite(payload, scales, lut, rate, delta, padded_cols):
    """Reject encodings whose selected codes overflow FP32 on reconstruction."""
    if payload.device.type == "meta" or scales.device.type == "meta" or lut.device.type == "meta":
        return
    if scales.device != payload.device:
        scales = scales.to(payload.device)
    if lut.device != payload.device:
        lut = lut.to(payload.device)
    _, fine_bits = _rate_layout(rate)
    lut_values = lut.double() / 64 if lut.dtype == torch.int8 else lut.double()
    max_decoded = lut_values.abs().max() + delta * ((1 << fine_bits) - 1) / 2
    safe_limit = torch.finfo(torch.float32).max / max_decoded * (1 - 2**-20)
    at_risk = scales.double() > safe_limit
    if not at_risk.any():
        return

    row_chunk = _BANDS_PER_CHUNK * 16
    tile_cols = padded_cols // 16
    tiles_per_chunk = _BANDS_PER_CHUNK * tile_cols
    packed_tiles = payload.reshape(-1, 4 * rate)
    chunks = torch.unique(torch.div(at_risk.nonzero().flatten(), row_chunk, rounding_mode="floor"))
    invalid = torch.zeros((), dtype=torch.bool, device=payload.device)
    for chunk in chunks.tolist():
        start = chunk * tiles_per_chunk
        tiles = packed_tiles[start : start + tiles_per_chunk]
        decoded = _decode_tiles(tiles, rate, delta, lut)
        decoded = decoded.reshape(-1, tile_cols, 16, 16).transpose(1, 2).reshape(-1, padded_cols)
        row = chunk * row_chunk
        reconstructed = decoded * scales[row : row + decoded.shape[0], None].float()
        invalid = invalid | (~torch.isfinite(reconstructed).all())
    if invalid.item():
        raise ValueError("FTQ reconstructed weights exceed FP32 range")


def _validate_band_reconstructed_finite(payload, scales, lut, bands, padded_cols):
    """Validate variable-rate FTQ bands without retaining a dense weight."""
    if payload.device.type == "meta" or scales.device.type == "meta" or lut.device.type == "meta":
        return
    if scales.device != payload.device:
        scales = scales.to(payload.device)
    if lut.device != payload.device:
        lut = lut.to(payload.device)
    tile_cols = padded_cols // 16
    row = 0
    for start, end, rate, delta in bands:
        if row + 16 > scales.numel():
            raise ValueError("FTQ row metadata exceeds the scale buffer")
        _, fine_bits = _rate_layout(rate)
        lut_values = lut.double() / 64 if lut.dtype == torch.int8 else lut.double()
        max_decoded = lut_values.abs().max() + delta * ((1 << fine_bits) - 1) / 2
        if float(max_decoded) != 0.0:
            safe_limit = torch.finfo(torch.float32).max / max_decoded * (1 - 2**-20)
            band_scales = scales[row : row + 16]
            if bool((band_scales.double() > safe_limit).any()):
                tiles = payload[start:end].view(-1, 4 * rate)
                weights = _decode_tiles(tiles, rate, delta, lut)
                weights = (
                    weights.reshape(-1, tile_cols, 16, 16)
                    .transpose(1, 2)
                    .reshape(-1, padded_cols)
                )
                reconstructed = weights * band_scales[:, None].float()
                if not bool(torch.isfinite(reconstructed).all()):
                    raise ValueError("FTQ reconstructed weights exceed FP32 range")
        row += 16


def _encode_weight(weight: torch.Tensor, rate: int, backend: str, *, fine_delta: float | None = None):
    _, fine_bits = _rate_layout(rate)
    kind = 2 if fine_bits else 0
    delta = _resolve_fine_delta(rate, 0.0 if fine_delta is None else fine_delta)
    native = _native_backend(weight.device, backend)
    rows, cols = weight.shape
    if not rows or not cols:
        raise ValueError("FTQ linear requires positive in_features and out_features")
    padded_rows = _align(rows, 16)
    padded_cols = _align(cols, 16)
    weight = weight.detach()
    lut = _builtin_lut(kind, weight.device)
    lut_values = lut.double() / 64 if lut.dtype == torch.int8 else lut.double()
    lut_rms = lut_values.square().mean().sqrt()
    min_scale = torch.tensor(_MIN_FP32_SUBNORMAL, dtype=torch.float32, device=weight.device)

    # Keep complete rows for the FP64 reduction. The cast and in-place square
    # need at most 12 bytes per element, with one row as the minimum.
    scale_rows = max(1, _ENCODE_CHUNK_BYTES // (cols * 12))
    padded_scales = torch.zeros(padded_rows, dtype=torch.float32, device=weight.device)
    scales = padded_scales[:rows]
    for start in range(0, rows, scale_rows):
        end = min(start + scale_rows, rows)
        squared = weight[start:end].float().double().square_()
        row_norms = squared.mean(dim=1).sqrt()
        row_scales = (row_norms / lut_rms).float()
        # A nonzero row whose computed scale rounds to zero still has a
        # representable positive scale: the smallest FP32 subnormal.
        row_scales = torch.where((row_scales == 0) & (row_norms > 0), min_scale, row_scales)
        scales[start:end].copy_(row_scales)
        del squared, row_norms, row_scales
    if not torch.isfinite(scales).all():
        # A non-finite FP32 weight always makes its row scale non-finite.
        # Distinguish input and scale overflow only on this error path.
        for start in range(0, rows, scale_rows):
            if not torch.isfinite(weight[start : start + scale_rows].float()).all():
                raise ValueError("FTQ encoding requires finite weights representable in FP32")
        raise ValueError("FTQ encoding requires FP32-representable row scales")
    batch_size = 4096 if native is not None else _ENCODE_BATCH
    emissions = None if native is not None else _emission_table(lut)
    tile_cols = padded_cols // 16
    tile_count = (padded_rows // 16) * tile_cols
    payload = torch.empty(tile_count * 4 * rate, dtype=torch.uint8, device=weight.device)
    payload_tiles = payload.view(-1, 4 * rate)
    tile_buffer = torch.empty((batch_size, 16, 16), dtype=torch.float32, device=weight.device)
    buffered = 0
    encoded_tiles = 0

    def flush(count):
        nonlocal buffered, encoded_tiles
        encoded = _encode_tiles(
            tile_buffer[:count], rate, delta, lut, gb10=native is not None, emissions=emissions
        )
        payload_tiles[encoded_tiles : encoded_tiles + count].copy_(encoded)
        encoded_tiles += count
        buffered = 0

    # Budget for the FP32 cast, normalized, padded and tile-order values.
    tiles_per_chunk = max(1, _ENCODE_CHUNK_BYTES // (16 * 16 * 16))
    row_chunk = max(1, tiles_per_chunk // tile_cols) * 16
    col_chunk = min(tiles_per_chunk, tile_cols) * 16
    # Column chunks only occur within a single 16-row band, preserving tile order.
    for start in range(0, rows, row_chunk):
        end = min(start + row_chunk, rows)
        block_rows = _align(end - start, 16)
        row_scales = scales[start:end]
        normalizer = torch.where(row_scales == 0, 1, row_scales)
        for left in range(0, cols, col_chunk):
            right = min(left + col_chunk, cols)
            block_cols = _align(right - left, 16)
            normalized = weight[start:end, left:right].float() / normalizer[:, None]
            padded = F.pad(normalized, (0, block_cols - (right - left), 0, block_rows - (end - start)))
            chunk_tiles = padded.reshape(block_rows // 16, 16, block_cols // 16, 16).transpose(1, 2).reshape(-1, 16, 16)
            offset = 0
            while offset < chunk_tiles.shape[0]:
                take = min(batch_size - buffered, chunk_tiles.shape[0] - offset)
                tile_buffer[buffered : buffered + take].copy_(chunk_tiles[offset : offset + take])
                buffered += take
                offset += take
                if buffered == batch_size:
                    flush(batch_size)
            del normalized, padded, chunk_tiles
    if buffered:
        flush(buffered)
    _validate_reconstructed_finite(payload, padded_scales, lut, rate, delta, padded_cols)
    return payload, padded_scales, kind, delta


def _iter_stored_rows(payload, scales, lut, rate, fine_delta, padded_cols, bands=None):
    tile_cols = padded_cols // 16
    if bands is None:
        tiles_per_chunk = _BANDS_PER_CHUNK * tile_cols
        packed_tiles = payload.reshape(-1, 4 * rate)
        chunks = ((part, rate, fine_delta) for part in packed_tiles.split(tiles_per_chunk))
    else:
        chunks = ((payload[start:end].view(-1, 4 * rate), rate, delta) for start, end, rate, delta in bands)
    row = 0
    for tiles, chunk_rate, delta in chunks:
        weights = _decode_tiles(tiles, chunk_rate, delta, lut)
        weights = weights.reshape(-1, tile_cols, 16, 16).transpose(1, 2).reshape(-1, padded_cols)
        end = row + weights.shape[0]
        yield weights * scales[row:end, None].float()
        row = end


def _linear_columns(activation, stored_rows, columns):
    """Project decoded row chunks into one logical-width output tensor."""
    output = activation.new_empty((*activation.shape[:-1], columns))
    offset = 0
    for rows in stored_rows:
        if offset >= columns:
            break
        chunk = F.linear(activation, rows)
        take = min(chunk.shape[-1], columns - offset)
        output[..., offset : offset + take].copy_(chunk[..., :take])
        offset += take
    if offset != columns:
        raise RuntimeError("FTQ packed rows did not cover the logical output width")
    return output


class _FTQExecution:
    @property
    def scales(self) -> torch.Tensor:
        # Preserve wire precision when a parent module is cast before inference.
        return self._scales_wire.view((torch.float16, torch.float32)[self._scale_kind])

    @property
    def lut(self) -> torch.Tensor:
        return self._lut_wire.view(torch.float16) if self._lut_kind >= 2 else self._lut_wire

    def _stored_rows(self):
        if self._flags & _VAR_RATE and self._bands is None:
            raise RuntimeError("FTQ variable-rate row metadata is not loaded")
        return _iter_stored_rows(
            self.payload,
            self.scales,
            self.lut,
            self._rate,
            self._effective_fine_delta,
            self._padded_cols,
            self._bands,
        )

    @torch.no_grad()
    def dequantize_weight(self) -> torch.Tensor:
        """Return the logical FP32 weight matrix for inspection or export."""
        weight = torch.cat(tuple(self._stored_rows()))
        if self.signs_in is not None:
            weight = hadamard_blocks(weight, 128) * _signs(self.signs_in)
        if self.signs_out is not None:
            weight = (hadamard_blocks(weight.T, 128) * _signs(self.signs_out)).T
        return weight[: self.out_features, : self.in_features].contiguous()

    @torch.no_grad()
    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype not in _FLOAT_DTYPES or x.shape[-1:] != (self.in_features,) or x.device != self.payload.device:
            raise ValueError("FTQ input must match in_features and device and use FP16, BF16 or FP32")
        if self._flags & _VAR_RATE and self._bands is None:
            raise RuntimeError("FTQ variable-rate row metadata is not loaded")
        if not x.numel():
            return x.new_empty((*x.shape[:-1], self.out_features))
        native = _native_backend(x.device, self._ftq_backend)
        with fp32_epilogue_context(x.device.type):
            activation = x
            if self.signs_in is not None:
                activation = F.pad(x.float(), (0, self._padded_cols - self.in_features))
                activation = hadamard_blocks(activation * _signs(self.signs_in), 128)
            if native is not None and self._bands is None:
                rotated = self.signs_out is not None
                output = native.project(
                    activation.reshape(-1, activation.shape[-1]),
                    self.payload,
                    self.scales,
                    self.lut,
                    None if rotated else self.bias,
                    out_features=self._padded_rows if rotated else self.out_features,
                    rate=self._rate,
                    delta=self._effective_fine_delta,
                    output_dtype=torch.float32 if rotated else x.dtype,
                ).reshape(*x.shape[:-1], -1)
                if not rotated:
                    return output
            else:
                activation = F.pad(activation.float(), (0, self._padded_cols - activation.shape[-1]))
                columns = self._padded_rows if self.signs_out is not None else self.out_features
                output = _linear_columns(activation, self._stored_rows(), columns)
            if self.signs_out is not None:
                output = hadamard_blocks(output, 128) * _signs(self.signs_out)
            output = output[..., : self.out_features]
            if self.bias is not None:
                output = output + self.bias.float()
            elif self.signs_out is not None and self.out_features < self._padded_rows:
                # A single-token slice can already be contiguous and still retain padding.
                return output.to(x.dtype, copy=True, memory_format=torch.contiguous_format)
        return output.to(x.dtype)


class FTQLinear(_FTQExecution, ForwardDtypeLockMixin, nn.Module):
    """Inference-only linear with packed FTQ weights and bounded decode scratch."""

    def __init__(
        self,
        *,
        shape: tuple[int, int],
        rate_q3: int,
        payload: torch.Tensor,
        scales: torch.Tensor,
        lut_kind: int,
        fine_delta: float,
        flags: int = 0,
        lut: torch.Tensor | None = None,
        signs_in: torch.Tensor | None = None,
        signs_out: torch.Tensor | None = None,
        row_meta: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        backend: str = "auto",
    ):
        super().__init__()
        _validate_backend(backend)
        self._ftq_backend = backend
        if len(shape) != 2 or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError("FTQ linear requires a positive two-dimensional logical shape")
        if type(flags) is not int or not 0 <= flags < 16:
            raise ValueError("FTQ linear supports v1 16×16 tiles (flags 0–15)")
        if type(lut_kind) is not int or not 0 <= lut_kind <= 3:
            raise ValueError("Unknown FTQ codebook kind")
        _rate_layout(rate_q3)
        if not math.isfinite(fine_delta) or fine_delta < 0:
            raise ValueError("FTQ fine_delta must be finite and nonnegative")

        self.out_features, self.in_features = shape
        self._padded_rows = _align(self.out_features, 128 if flags & _ROT_OUT else 16)
        self._padded_cols = _align(self.in_features, 128 if flags & _ROT_IN else 16)
        self._flags = flags
        self._rate = rate_q3
        self._fine_delta = fine_delta
        self._effective_fine_delta = _resolve_fine_delta(rate_q3, fine_delta)
        self._lut_kind = lut_kind
        self._scale_kind = int(scales.dtype == torch.float32)
        if payload.ndim != 1 or payload.dtype != torch.uint8:
            raise ValueError("FTQ payload must be a one-dimensional U8 tensor")
        _check_tensor(scales, (self._padded_rows,), (torch.float16, torch.float32)[self._scale_kind], "scales")
        _validate_scales(scales)

        tile_rows = self._padded_rows // 16
        self._bands = None
        if flags & _VAR_RATE:
            _check_tensor(row_meta, (tile_rows, 16), torch.uint8, "row_meta")
            self._bands, expected_bytes = _parse_row_bands(row_meta, self._padded_cols)
        else:
            if row_meta is not None:
                raise ValueError("FTQ row_meta requires the variable-rate flag")
            expected_bytes = tile_rows * (self._padded_cols // 16) * 4 * rate_q3
        if payload.numel() != expected_bytes:
            raise ValueError(f"FTQ payload has {payload.numel()} bytes, expected {expected_bytes}")

        if flags & _CUSTOM_LUT:
            dtype = torch.int8 if lut_kind < 2 else torch.float16
            _check_tensor(lut, (512 if lut_kind & 1 else 1024, 2), dtype, "lut")
            if not torch.isfinite(lut).all() or (lut < 0).any():
                raise ValueError("FTQ codebook magnitudes must be finite and nonnegative")
        else:
            if lut is not None:
                raise ValueError("FTQ embedded codebooks require the custom codebook flag")
            lut = _builtin_lut(lut_kind, payload.device)

        for tensor, flag, size, name in (
            (signs_in, _ROT_IN, self._padded_cols, "signs_in"),
            (signs_out, _ROT_OUT, self._padded_rows, "signs_out"),
        ):
            if flags & flag:
                _check_tensor(tensor, (size // 8,), torch.uint8, name)
            elif tensor is not None:
                raise ValueError(f"FTQ {name} requires the corresponding rotation flag")

        if bias is not None and (bias.shape != (self.out_features,) or bias.dtype not in _FLOAT_DTYPES):
            raise ValueError("FTQ bias must be a floating-point vector of length out_features")
        for name, tensor in (
            ("payload", payload),
            ("row_meta", row_meta),
            ("_scales_wire", scales.contiguous().view((torch.int16, torch.int32)[self._scale_kind])),
            ("_lut_wire", lut.contiguous().view(torch.int16) if lut_kind >= 2 else lut),
            ("signs_in", signs_in),
            ("signs_out", signs_out),
            ("bias", bias),
        ):
            if tensor is not None and tensor.device != payload.device:
                raise ValueError(f"FTQ {name} must be on the same device as the payload")
            self.register_buffer(name, None if tensor is None else tensor.detach().contiguous(), persistent=True)
        self._validate_loaded_state()

    def _validate_loaded_state(
        self,
        *,
        payload=None,
        scales=None,
        lut=None,
        bias=None,
        bands=None,
    ) -> None:
        payload = self.payload if payload is None else payload
        scales = self.scales if scales is None else scales
        lut = self.lut if lut is None else lut
        if bias is None:
            bias = getattr(self, "bias", None)
        if self._flags & _CUSTOM_LUT:
            if lut.device.type != "meta" and (
                not bool(torch.isfinite(lut).all()) or bool((lut < 0).any())
            ):
                raise ValueError("FTQ codebook magnitudes must be finite and nonnegative")
        if bias is not None and bias.device.type != "meta":
            if not bool(torch.isfinite(bias).all()):
                raise ValueError("FTQ bias must be finite")
        if self._flags & _VAR_RATE:
            band_list = self._bands if bands is None else bands
            if band_list is None:
                return
            _validate_band_reconstructed_finite(
                payload, scales, lut, band_list, self._padded_cols
            )
        else:
            _validate_reconstructed_finite(
                payload,
                scales,
                lut,
                self._rate,
                self._effective_fine_delta,
                self._padded_cols,
            )

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        if self._flags & _VAR_RATE and any(prefix + name in state_dict for name in self._buffers):
            require_no_forward(self, "load FTQ weights")
            row_meta = state_dict.get(f"{prefix}row_meta", self.row_meta)
            payload = state_dict.get(f"{prefix}payload", self.payload)
            try:
                _check_tensor(row_meta, (self._padded_rows // 16, 16), torch.uint8, "row_meta")
                if not isinstance(payload, torch.Tensor) or payload.ndim != 1 or payload.dtype != torch.uint8:
                    raise ValueError("FTQ payload must be a one-dimensional U8 tensor")
                bands, expected_bytes = _parse_row_bands(row_meta, self._padded_cols)
            except ValueError as exc:
                error_msgs.append(f"{self.__class__.__name__}: {exc}")
                return
            if payload.numel() != expected_bytes:
                error_msgs.append(
                    f"{self.__class__.__name__}: FTQ payload has {payload.numel()} bytes, "
                    f"expected {expected_bytes}"
                )
                return
            # PyTorch requires matching shapes in both load modes and would
            # still copy the other buffers after reporting a payload mismatch.
            if payload.shape != self.payload.shape:
                error_msgs.append(
                    f"size mismatch for {prefix}payload: FTQ checkpoint has {payload.numel()} bytes, "
                    f"but the destination has {self.payload.numel()}"
                )
                return
            try:
                scales_wire = state_dict.get(f"{prefix}_scales_wire", self._scales_wire)
                _check_tensor(
                    scales_wire,
                    (self._padded_rows,),
                    self._scales_wire.dtype,
                    "_scales_wire",
                )
                candidate_scales = scales_wire.view(
                    (torch.float16, torch.float32)[self._scale_kind]
                )
                _validate_scales(candidate_scales)
                lut_wire = state_dict.get(f"{prefix}_lut_wire", self._lut_wire)
                candidate_lut = (
                    lut_wire.view(torch.float16) if self._lut_kind >= 2 else lut_wire
                )
                if self._flags & _CUSTOM_LUT:
                    _check_tensor(
                        candidate_lut, self.lut.shape, self.lut.dtype, "lut"
                    )
                else:
                    candidate_lut = self.lut
                candidate_bias = state_dict.get(
                    f"{prefix}bias", getattr(self, "bias", None)
                )
                self._validate_loaded_state(
                    payload=payload,
                    scales=candidate_scales,
                    lut=candidate_lut,
                    bias=candidate_bias,
                    bands=bands,
                )
            except ValueError as exc:
                error_msgs.append(f"{self.__class__.__name__}: {exc}")
                return
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )
            self._bands = bands
            return
        if any(prefix + name in state_dict for name in self._buffers):
            try:
                candidate_payload = state_dict.get(
                    f"{prefix}payload", self.payload
                )
                _check_tensor(
                    candidate_payload, self.payload.shape, torch.uint8, "payload"
                )
                scales_wire = state_dict.get(f"{prefix}_scales_wire", self._scales_wire)
                _check_tensor(
                    scales_wire,
                    (self._padded_rows,),
                    self._scales_wire.dtype,
                    "_scales_wire",
                )
                candidate_scales = scales_wire.view(
                    (torch.float16, torch.float32)[self._scale_kind]
                )
                _validate_scales(candidate_scales)
                lut_wire = state_dict.get(f"{prefix}_lut_wire", self._lut_wire)
                candidate_lut = (
                    lut_wire.view(torch.float16) if self._lut_kind >= 2 else lut_wire
                )
                if self._flags & _CUSTOM_LUT:
                    _check_tensor(
                        candidate_lut, self.lut.shape, self.lut.dtype, "lut"
                    )
                else:
                    candidate_lut = self.lut
                candidate_bias = state_dict.get(
                    f"{prefix}bias", getattr(self, "bias", None)
                )
                self._validate_loaded_state(
                    payload=candidate_payload,
                    scales=candidate_scales,
                    lut=candidate_lut,
                    bias=candidate_bias,
                )
            except ValueError as exc:
                error_msgs.append(f"{self.__class__.__name__}: {exc}")
                return
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, *, bits: float = 4.0, backend: str = "auto"):
        """Encode an ordinary PyTorch linear at a fixed FTQ bitrate."""
        _validate_backend(backend)
        if not math.isfinite(bits) or not 1 <= bits <= 8 or bits * 8 != int(bits * 8):
            raise ValueError("FTQ bits must be in [1, 8] in increments of 0.125")
        rate = int(bits * 8)
        payload, scales, kind, delta = _encode_weight(linear.weight, rate, backend)
        return cls(
            shape=tuple(linear.weight.shape),
            rate_q3=rate,
            payload=payload,
            scales=scales,
            lut_kind=kind,
            fine_delta=delta,
            bias=None if linear.bias is None else linear.bias.detach().clone(),
            backend=backend,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward(x)

    @classmethod
    def from_safetensors(
        cls, path: str | Path, weight_name: str, *, device: str | torch.device = "cpu", backend: str = "auto"
    ):
        """Load a named linear weight and its optional sibling bias from an FTQ v1 file."""
        with safe_open(path, device=str(device)) as reader:
            metadata = reader.metadata() or {}
            if metadata.get("ftq.schema") != "1":
                raise ValueError("Expected FTQ Safetensors schema v1")
            manifest = json.loads(metadata["ftq.manifest"])[weight_name]
            flags = manifest["flags"]
            custom = flags & _CUSTOM_LUT
            provenance = manifest["lut_id"], manifest["lut_version"]
            if manifest["format_version"] != 1 or provenance != ((0, 0) if custom else (1, 1)):
                raise ValueError("Unsupported FTQ format or codebook revision")
            if manifest.get("shard") is not None:
                raise ValueError("FTQ tensor-parallel shard metadata requires an assembled logical weight")
            components = dict(manifest["components"])
            keys = set(reader.keys())
            for role in ("signs_in", "signs_out"):
                if role not in components:
                    key = manifest.get(f"{role}_key", f"{weight_name}.ftq.{role}")
                    components[role] = key if key in keys else f"{weight_name}.{role}"
            sections = {
                "payload": 1,
                "scales": 1,
                "lut": custom,
                "signs_in": flags & _ROT_IN,
                "signs_out": flags & _ROT_OUT,
                "row_meta": flags & _VAR_RATE,
            }
            buffers = {role: reader.get_tensor(components[role]) for role, present in sections.items() if present}
            scale_kind = manifest["scale_kind"]
            if scale_kind not in (0, 1) or buffers["scales"].dtype != (torch.float16, torch.float32)[scale_kind]:
                raise ValueError("FTQ scale_kind does not match stored scales")
            stem, _, _ = weight_name.rpartition(".")
            bias_key = f"{stem}.bias" if stem else "bias"
            bias = reader.get_tensor(bias_key) if bias_key in keys else None
        return cls(
            shape=tuple(manifest["logical_shape"]),
            rate_q3=manifest["rate_q3"],
            flags=flags,
            lut_kind=manifest["lut_kind"],
            fine_delta=struct.unpack("<f", struct.pack("<I", manifest["fine_delta_bits"]))[0],
            bias=bias,
            backend=backend,
            **buffers,
        )

    def save_safetensors(self, path: str | Path, weight_name: str = "weight"):
        """Save this packed linear as a single entry in FTQ Safetensors v1."""
        tensors = {}
        components = {}
        for role in ("payload", "scales", "lut", "signs_in", "signs_out", "row_meta"):
            tensor = getattr(self, role)
            if tensor is not None and (role != "lut" or self._flags & _CUSTOM_LUT):
                key = f"{weight_name}.ftq.{role}"
                tensors[key] = tensor.cpu().contiguous()
                components[role] = key
        if self.bias is not None:
            stem, _, _ = weight_name.rpartition(".")
            tensors[f"{stem}.bias" if stem else "bias"] = self.bias.cpu().contiguous()
        custom = bool(self._flags & _CUSTOM_LUT)
        manifest = {
            weight_name: {
                "format_version": 1,
                "logical_shape": [self.out_features, self.in_features],
                "flags": self._flags,
                "rate_q3": self._rate,
                "scale_kind": self._scale_kind,
                "lut_kind": self._lut_kind,
                "lut_id": int(not custom),
                "lut_version": int(not custom),
                "components": components,
                "fine_delta_bits": struct.unpack("<I", struct.pack("<f", self._fine_delta))[0],
            }
        }
        SafeTensors.save(
            path, tensors, metadata={"ftq.schema": "1", "ftq.manifest": json.dumps(manifest)}, durable=True
        )


class FTQModelLinear(_FTQExecution, WeightOnlyQuantLinear):
    """Fixed-rate FTQ projection registered with the GPT-QModel checkpoint loader."""

    SUPPORTS_BACKENDS = [BACKEND.FTQ, BACKEND.FTQ_TORCH]
    SUPPORTS_METHODS = [METHOD.FTQ]
    SUPPORTS_FORMATS = {FORMAT.FTQ: 100}
    SUPPORTS_BITS = METHOD_SUPPORTED_BITS[METHOD.FTQ]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = "FTQ dispatches packed projection kernels outside the compiled graph."
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_DEVICES = [DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = list(_FLOAT_DTYPES)

    QUANT_TYPE = "ftq"
    CHECKPOINT_REQUIRED_BUFFERS = ("ftq_payload", "ftq_scales", "ftq_signs_in", "bias")
    CHECKPOINT_EXACT_DTYPE_BUFFERS = ("bias",)
    _bands = None
    signs_out = None
    _scale_kind = 1
    _flags = _ROT_IN

    def __init__(
        self,
        bits,
        in_features,
        out_features,
        bias=False,
        *,
        adapter=None,
        register_buffers=True,
        dtype=None,
        pack_dtype=torch.int32,
        backend=BACKEND.FTQ,
        name=None,
        fine_delta_mode="canonical",
        **kwargs,
    ):
        if fine_delta_mode not in ("canonical", "legacy"):
            raise ValueError("FTQ fine_delta_mode must be `canonical` or `legacy`")
        super().__init__(
            bits=bits,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            backend=backend,
            adapter=adapter,
            name=name,
            register_buffers=False,
            dtype=dtype,
            pack_dtype=pack_dtype,
            **kwargs,
        )
        self._rate = int(normalize_ftq_bits(bits) * 8)
        self._padded_rows = _align(out_features, 16)
        self._padded_cols = _align(in_features, 128)
        _, fine_bits = _rate_layout(self._rate)
        self._lut_kind = 2 if fine_bits else 0
        if fine_delta_mode == "legacy":
            self._fine_delta = 1 / (1 << fine_bits) if fine_bits else 0.0
        else:
            self._fine_delta = _resolve_fine_delta(self._rate, 0.0)
        self._effective_fine_delta = _resolve_fine_delta(self._rate, self._fine_delta)
        self._ftq_backend = "torch" if self.backend == BACKEND.FTQ_TORCH else "auto"
        if register_buffers:
            byte_count = self._padded_rows * self._padded_cols // 256 * (4 * self._rate)
            self.register_buffer("ftq_payload", torch.zeros(byte_count, dtype=torch.uint8))
            self.register_buffer("ftq_scales", torch.zeros(self._padded_rows, dtype=torch.int32))
            self.register_buffer("ftq_signs_in", torch.zeros(self._padded_cols // 8, dtype=torch.uint8))
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32) if bias else None)

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        out_features = int(module_config["out_features"])
        rows = _align(out_features, 16)
        cols = _align(int(module_config["in_features"]), 128)
        rate = int(normalize_ftq_bits(module_config["bits"]) * 8)
        rules = {
            "ftq_payload": TensorRule.fixed((rows * cols // 256 * 4 * rate,), (torch.uint8,)),
            "ftq_scales": TensorRule.fixed((rows,), (torch.int32,)),
            "ftq_signs_in": TensorRule.fixed((cols // 8,), (torch.uint8,)),
        }
        if module_config.get("bias"):
            rules["bias"] = TensorRule.fixed((out_features,), (torch.float32,))
        return rules

    @property
    def payload(self):
        return self.ftq_payload

    @property
    def signs_in(self):
        return self.ftq_signs_in

    @property
    def _scales_wire(self):
        return self.ftq_scales

    @property
    def lut(self):
        return _model_lut(self._lut_kind, self.payload.device)

    def _weight_to_matrix(self, linear):
        return linear.weight.T if isinstance(linear, Conv1D) else linear.weight

    @torch.no_grad()
    def pack_original(self, linear, scales=None, zeros=None, g_idx=None, *, device=None, **kwargs):
        bias = None
        if linear.bias is not None:
            source = linear.bias.detach().to(device="cpu")
            bias = source.to(dtype=torch.float32, copy=True)
            if not torch.equal(bias.to(torch.float64), source.to(torch.float64)):
                raise ValueError(
                    f"FTQModelLinear `{self.name}`: bias values cannot be stored exactly as float32."
                )
        weight = self._weight_to_matrix(linear)
        if device is not None:
            weight = weight.to(device=device)
        generator = torch.Generator(device="cpu").manual_seed(0x465451)
        signs = torch.randint(256, (self._padded_cols // 8,), generator=generator, dtype=torch.uint8, device="cpu")
        rotated = F.pad(weight.float(), (0, self._padded_cols - self.in_features))
        rotated = hadamard_blocks(rotated * _signs(signs.to(weight.device)), 128)
        payload, scales, _, _ = _encode_weight(
            rotated,
            self._rate,
            self._ftq_backend,
            fine_delta=self._fine_delta,
        )
        self.register_buffer("ftq_signs_in", signs)
        self.register_buffer("ftq_payload", payload.cpu())
        self.register_buffer("ftq_scales", scales.cpu().view(torch.int32))
        self.register_buffer("bias", bias)

    pack = pack_original

    def effective_weight(self):
        return self.dequantize_weight()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward(x)

    def _validate_loaded_state(self) -> None:
        scales = self.ftq_scales.view(torch.float32)
        _validate_scales(scales)
        _validate_reconstructed_finite(
            self.ftq_payload,
            scales,
            self.lut,
            self._rate,
            self._effective_fine_delta,
            self._padded_cols,
        )
        bias = getattr(self, "bias", None)
        if bias is not None and bias.device.type != "meta":
            if not bool(torch.isfinite(bias).all()):
                raise ValueError("FTQ bias must be finite")

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        scale_key = prefix + "ftq_scales"
        payload_key = prefix + "ftq_payload"
        bias_key = prefix + "bias"
        if any(key in state_dict for key in (scale_key, payload_key, bias_key)):
            scales_wire = state_dict.get(scale_key, self.ftq_scales)
            payload = state_dict.get(payload_key, self.ftq_payload)
            bias = state_dict.get(bias_key, getattr(self, "bias", None))
            try:
                # PyTorch can cast on copy or replace the dtype on assignment.
                _check_tensor(scales_wire, (self._padded_rows,), torch.int32, "ftq_scales")
                scales = scales_wire.view(torch.float32)
                _validate_scales(scales)
                _check_tensor(
                    payload, self.ftq_payload.shape, torch.uint8, "ftq_payload"
                )
                if (
                    payload.device.type != "meta"
                    and scales.device.type != "meta"
                ):
                    lut = _model_lut(self._lut_kind, payload.device)
                    _validate_reconstructed_finite(
                        payload,
                        scales,
                        lut,
                        self._rate,
                        self._effective_fine_delta,
                        self._padded_cols,
                    )
                if (
                    bias is not None
                    and bias.device.type != "meta"
                    and not bool(torch.isfinite(bias).all())
                ):
                    raise ValueError("FTQ bias must be finite")
            except ValueError as exc:
                label = scale_key if scale_key in state_dict else self.__class__.__name__
                error_msgs.append(f"{label}: {exc}")
                return
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def post_init(self):
        self._validate_loaded_state()
        super().post_init()


@functools.lru_cache(maxsize=None)
def _model_lut(kind, device):
    return _builtin_lut(kind, device)


class FTQGroupedLinear(ForwardDtypeLockMixin, nn.Module):
    """Run contiguous routed tokens through a bank of homogeneous FTQ experts.

    Supplying both gate and up banks selects a fused FP32 SiLU-and-multiply
    epilogue. A separate bank can apply the down projections to that output.
    """

    def __init__(
        self,
        experts: Sequence[FTQLinear | FTQModelLinear],
        *,
        up: Sequence[FTQLinear | FTQModelLinear] | None = None,
        backend: str = "auto",
    ):
        super().__init__()
        _validate_backend(backend)
        if not experts or (up is not None and len(up) != len(experts)):
            raise ValueError("FTQ grouped banks must have the same nonzero expert count")
        all_experts = tuple(experts) + (() if up is None else tuple(up))
        first = all_experts[0]
        fields = (
            "in_features",
            "out_features",
            "_padded_rows",
            "_padded_cols",
            "_rate",
            "_fine_delta",
            "_lut_kind",
            "_scale_kind",
        )
        reference = tuple(getattr(first, field) for field in fields)
        for linear in all_experts:
            if (
                linear._flags & ~(_CUSTOM_LUT | _ROT_IN)
                or tuple(getattr(linear, field) for field in fields) != reference
            ):
                raise ValueError(
                    "FTQ grouped banks require fixed-rate experts with matching shape and codebook layout"
                )
            if linear.payload.device != first.payload.device:
                raise ValueError("All FTQ experts must reside on the same device")
            if (linear.signs_in is None) != (first.signs_in is None) or (
                first.signs_in is not None and not torch.equal(linear.signs_in, first.signs_in)
            ):
                raise ValueError("FTQ grouped experts must share their input rotation")
        for field, value in zip(fields, reference):
            setattr(self, field, value)
        self._effective_fine_delta = _resolve_fine_delta(self._rate, self._fine_delta)
        self._gated = up is not None
        self._experts = len(experts)
        self._ftq_backend = backend
        self.register_buffer("payload", torch.stack([m.payload for m in all_experts]))
        self.register_buffer("signs_in", None if first.signs_in is None else first.signs_in.clone())
        self.register_buffer("_scales_wire", torch.stack([m._scales_wire for m in all_experts]))
        self.register_buffer(
            "_lut_wire", torch.stack([m.lut.view(torch.int16) if self._lut_kind >= 2 else m.lut for m in all_experts])
        )
        bias = None
        if any(m.bias is not None for m in all_experts):
            bias = torch.stack(
                [
                    m.bias
                    if m.bias is not None
                    else torch.zeros(self.out_features, device=first.payload.device, dtype=torch.float32)
                    for m in all_experts
                ]
            )
        self.register_buffer("bias", bias)

        count = len(all_experts)
        expected_bytes = (self._padded_rows // 16) * (self._padded_cols // 16) * 4 * self._rate
        if self.payload.dtype != torch.uint8 or self.payload.shape != (count, expected_bytes):
            raise ValueError("FTQ grouped payload must contain one fixed-rate bank per expert")
        scales = self._scales_wire.view((torch.float16, torch.float32)[self._scale_kind])
        if scales.shape != (count, self._padded_rows):
            raise ValueError("FTQ grouped scales must match the expert rows and scale width")
        _validate_scales(scales, prefix="FTQ grouped")
        lut = self._lut_wire.view(torch.float16) if self._lut_kind >= 2 else self._lut_wire
        expected_lut_shape = (count, 512 if self._lut_kind & 1 else 1024, 2)
        if lut.shape != expected_lut_shape:
            raise ValueError("FTQ grouped codebook must match the expert codebook layout")
        if not torch.isfinite(lut).all() or (lut < 0).any():
            raise ValueError("FTQ grouped codebook magnitudes must be finite and nonnegative")
        if self.bias is not None and (
            self.bias.shape != (count, self.out_features) or self.bias.dtype not in _FLOAT_DTYPES
        ):
            raise ValueError("FTQ grouped bias must match the expert outputs and use a floating dtype")
        if any(
            tensor is not None and tensor.device != self.payload.device
            for tensor in (self.signs_in, self._scales_wire, self._lut_wire, self.bias)
        ):
            raise ValueError("All FTQ grouped buffers must reside on the same device")

    def _project_fallback(self, bank, tokens, scales, lut):
        with fp32_epilogue_context(tokens.device.type):
            activation = F.pad(tokens, (0, self._padded_cols - tokens.shape[-1]))
            output = _linear_columns(
                activation,
                _iter_stored_rows(
                    self.payload[bank],
                    scales[bank],
                    lut[bank],
                    self._rate,
                    self._effective_fine_delta,
                    self._padded_cols,
                ),
                self.out_features,
            )
            if self.bias is not None:
                output = output + self.bias[bank].float()
        return output

    @torch.no_grad()
    def forward(self, x: torch.Tensor, tokens_per_expert: Sequence[int]) -> torch.Tensor:
        counts = tuple(tokens_per_expert)
        if (
            x.ndim != 2
            or x.shape[-1] != self.in_features
            or x.device != self.payload.device
            or x.dtype not in _FLOAT_DTYPES
        ):
            raise ValueError("FTQ grouped input must be a matching two-dimensional FP16, BF16 or FP32 tensor")
        if (
            len(counts) != self._experts
            or any(type(n) is not int or n < 0 for n in counts)
            or sum(counts) != x.shape[0]
        ):
            raise ValueError("FTQ grouped token counts must be nonnegative and sum to the routed token count")
        if not x.numel():
            return x.new_empty((0, self.out_features))

        scales = self._scales_wire.view((torch.float16, torch.float32)[self._scale_kind])
        lut = self._lut_wire.view(torch.float16) if self._lut_kind >= 2 else self._lut_wire
        native = _native_backend(x.device, self._ftq_backend)
        if self.signs_in is not None:
            padded = F.pad(x.float(), (0, self.signs_in.numel() * 8 - self.in_features))
            activation = hadamard_blocks(padded * _signs(self.signs_in), 128)
        else:
            activation = x
        if native is not None:
            return native.project(
                activation,
                self.payload,
                scales,
                lut,
                self.bias,
                out_features=self.out_features,
                rate=self._rate,
                delta=self._effective_fine_delta,
                output_dtype=x.dtype,
                groups=counts,
                gated=self._gated,
            )

        result = []
        for expert, tokens in enumerate(activation.split(counts)):
            if tokens.shape[0]:
                wide = tokens.float()
                gate = self._project_fallback(expert, wide, scales, lut)
                if self._gated:
                    gate = F.silu(gate) * self._project_fallback(expert + self._experts, wide, scales, lut)
                result.append(gate)
        return torch.cat(result).to(x.dtype)
