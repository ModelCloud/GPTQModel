# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed codec for AffineQuant (layout ``affinequant-v1``).

The layout stores one FP16 scale per output row and contiguous input group,
low-bit-first packed integer codes for the transformed weights, and (for the
asymmetric grid) a parallel low-bit-first stream of packed zero points. The
codec is self-contained and independent of any reference implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


LAYOUT_ID = "affinequant-v1"
LAYOUT_VERSION = LAYOUT_ID
AFFINEQUANT_LAYOUT_VERSION = LAYOUT_VERSION
SUPPORTED_BITS = (2, 3, 4, 8)

_MIN_SCALE = 1e-5
_MAX_SCALE = 1e4
_MAX_ZERO_POINT = 1e4
_CHUNK_ELEMENTS = 1 << 21

_INTEGER_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)

__all__ = [
    "LAYOUT_ID",
    "LAYOUT_VERSION",
    "AFFINEQUANT_LAYOUT_VERSION",
    "SUPPORTED_BITS",
    "AffineQuantGrid",
    "validate_layout_version",
    "validate_bits",
    "validate_group_size",
    "group_count",
    "group_widths",
    "packed_bytes",
    "packed_zero_bytes",
    "payload_bytes",
    "stored_bpw",
    "pack_codes",
    "unpack_codes",
    "pack_values",
    "unpack_values",
    "encode_weight",
    "decode_weight",
    "validate_tensors",
]


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"AffineQuant {name} got invalid positive integer {value!r}.")
    return int(value)


def _validate_nonnegative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"AffineQuant {name} got invalid non-negative integer {value!r}.")
    return int(value)


def validate_bits(bits) -> int:
    """Validate and return a supported AffineQuant bit width."""

    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(f"AffineQuant bits must be one of {SUPPORTED_BITS}, got {bits!r}.")
    return int(bits)


def validate_layout_version(layout_version) -> str:
    """Validate a supported AffineQuant checkpoint layout version."""

    if layout_version != LAYOUT_ID:
        raise ValueError(
            f"AffineQuant layout_version must be {LAYOUT_ID!r}, got {layout_version!r}."
        )
    return str(layout_version)


def validate_group_size(group_size):
    """Validate a group size: ``None``, ``-1``, or a positive integer."""

    if group_size is None:
        return None
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(f"AffineQuant group_size must be None, -1, or positive, got {group_size!r}.")
    if group_size == 0 or group_size < -1:
        raise ValueError(f"AffineQuant group_size must be None, -1, or positive, got {group_size!r}.")
    return int(group_size)


def _validate_sym(sym) -> bool:
    if not isinstance(sym, bool):
        raise ValueError(f"AffineQuant sym must be a bool, got {sym!r}.")
    return sym


def group_widths(in_features: int, group_size) -> tuple[int, ...]:
    """Return the number of input columns in each contiguous group."""

    in_features = _validate_positive_int(in_features, "in_features")
    group_size = validate_group_size(group_size)
    if group_size is None or group_size <= 0 or group_size >= in_features:
        return (in_features,)
    full, remainder = divmod(in_features, group_size)
    widths = [group_size] * full
    if remainder:
        widths.append(remainder)
    return tuple(widths)


def group_count(in_features: int, group_size) -> int:
    """Number of input groups for one output row."""

    return len(group_widths(in_features, group_size))


def packed_bytes(in_features: int, bits: int) -> int:
    """Packed code bytes for one output row."""

    in_features = _validate_positive_int(in_features, "in_features")
    bits = validate_bits(bits)
    return (in_features * bits + 7) // 8


def packed_zero_bytes(groups: int, bits: int) -> int:
    """Packed zero-point bytes for one output row."""

    groups = _validate_positive_int(groups, "groups")
    bits = validate_bits(bits)
    return (groups * bits + 7) // 8


def payload_bytes(
    out_features: int,
    in_features: int,
    group_size,
    bits: int,
    sym: bool,
) -> int:
    """Physical payload bytes of one projection (codes, scales, zero points)."""

    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    bits = validate_bits(bits)
    sym = _validate_sym(sym)
    groups = group_count(in_features, group_size)
    total = out_features * packed_bytes(in_features, bits)
    total += out_features * groups * 2  # FP16 scales
    if not sym:
        total += out_features * packed_zero_bytes(groups, bits)
    return total


def stored_bpw(
    out_features: int,
    in_features: int,
    group_size,
    bits: int,
    sym: bool,
    *,
    include_inverse: bool = False,
    include_shift: bool = False,
    include_bias: bool = False,
    inverse_layout: str = "matrix",
    inverse_bytes: int = 2,
    shift_bytes: int = 2,
    bias_bytes: int = 4,
) -> float:
    """Stored bits per weight including all optional folded metadata."""

    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    for flag, name in (
        (include_inverse, "include_inverse"),
        (include_shift, "include_shift"),
        (include_bias, "include_bias"),
    ):
        if not isinstance(flag, bool):
            raise ValueError(f"AffineQuant {name} must be a bool, got {flag!r}.")
    if inverse_layout not in ("matrix", "diagonal"):
        raise ValueError(f"AffineQuant inverse_layout must be 'matrix' or 'diagonal', got {inverse_layout!r}.")
    inverse_bytes = _validate_nonnegative_int(inverse_bytes, "inverse_bytes")
    shift_bytes = _validate_nonnegative_int(shift_bytes, "shift_bytes")
    bias_bytes = _validate_nonnegative_int(bias_bytes, "bias_bytes")

    total = payload_bytes(out_features, in_features, group_size, bits, sym)
    if include_inverse:
        inverse_count = in_features if inverse_layout == "diagonal" else in_features * in_features
        total += inverse_count * inverse_bytes
    if include_shift:
        total += in_features * shift_bytes
    if include_bias:
        total += out_features * bias_bytes
    return 8.0 * total / (out_features * in_features)


@dataclass
class AffineQuantGrid:
    """Encoded AffineQuant payload for one linear projection."""

    scales: torch.Tensor
    zeros_packed: Optional[torch.Tensor]
    zeros_values: Optional[torch.Tensor]
    codes: torch.Tensor
    decoded: Optional[torch.Tensor]


def _validate_code_values(values: torch.Tensor, bits: int, name: str) -> torch.Tensor:
    if not isinstance(values, torch.Tensor):
        raise ValueError(f"AffineQuant {name} must be a torch.Tensor.")
    if values.ndim != 2:
        raise ValueError(f"AffineQuant {name} must be two-dimensional, got shape {tuple(values.shape)}.")
    if values.shape[0] <= 0 or values.shape[1] <= 0:
        raise ValueError(f"AffineQuant {name} must have positive dimensions, got {tuple(values.shape)}.")
    if values.dtype not in _INTEGER_DTYPES:
        raise ValueError(f"AffineQuant {name} must have an integer dtype, got {values.dtype}.")
    upper = 1 << bits
    minimum = int(values.min())
    maximum = int(values.max())
    if minimum < 0 or maximum >= upper:
        raise ValueError(f"AffineQuant {name} values must lie in [0, {upper - 1}] for {bits}-bit storage.")
    return values


def _pack_layout(columns: int, bits: int, device: torch.device):
    """Column-to-byte mapping for the low-bit-first stream layout."""

    indices = torch.arange(columns, dtype=torch.int64, device=device)
    start = indices * bits
    byte_index = start // 8
    shift = (start % 8).to(torch.int32)
    needs_high = (shift + bits) > 8
    high_columns = byte_index[needs_high] + 1 if bool(needs_high.any()) else None
    return byte_index, shift, needs_high, high_columns


def _pack_into(
    values: torch.Tensor,
    out: torch.Tensor,
    columns: int,
    bits: int,
    layout=None,
) -> torch.Tensor:
    """Fill a preallocated packed stream from integer values."""

    rows = int(values.shape[0])
    out_bytes = int(out.shape[1])
    device = values.device
    byte_index, shift, needs_high, high_columns = _pack_layout(columns, bits, device) if layout is None else layout
    any_high = high_columns is not None
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        chunk_rows = stop_row - start_row
        chunk = values[start_row:stop_row].to(torch.int32)
        chunk.bitwise_left_shift_(shift)
        buffer = torch.zeros((chunk_rows, out_bytes), dtype=torch.int32, device=device)
        if any_high:
            low = chunk & 0xFF
            buffer.scatter_add_(
                1,
                byte_index.unsqueeze(0).expand(chunk_rows, columns),
                low,
            )
            del low
            high = chunk.bitwise_right_shift_(8)
            high.bitwise_and_(0xFF)
            buffer.scatter_add_(
                1,
                high_columns.unsqueeze(0).expand(chunk_rows, high_columns.numel()),
                high[:, needs_high],
            )
            del high
        else:
            buffer.scatter_add_(
                1,
                byte_index.unsqueeze(0).expand(chunk_rows, columns),
                chunk,
            )
        del chunk
        out[start_row:stop_row] = buffer.to(torch.uint8)
        del buffer
    return out


def _pack_stream(values: torch.Tensor, columns: int, bits: int) -> torch.Tensor:
    """Pack integer values row-major, low bits first, into uint8 bytes."""

    rows = int(values.shape[0])
    out_bytes = (columns * bits + 7) // 8
    out = torch.empty((rows, out_bytes), dtype=torch.uint8, device=values.device)
    return _pack_into(values, out, columns, bits)


def _validate_packed(
    packed: torch.Tensor,
    rows: int,
    columns: int,
    bits: int,
    name: str,
) -> torch.Tensor:
    if not isinstance(packed, torch.Tensor):
        raise ValueError(f"AffineQuant packed {name} must be a torch.Tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError(f"AffineQuant packed {name} must be uint8, got {packed.dtype}.")
    if packed.ndim != 2:
        raise ValueError(f"AffineQuant packed {name} must be two-dimensional, got shape {tuple(packed.shape)}.")
    expected = (rows, (columns * bits + 7) // 8)
    if tuple(packed.shape) != expected:
        raise ValueError(f"AffineQuant packed {name} must have shape {expected}, got {tuple(packed.shape)}.")
    remainder = (columns * bits) % 8
    if remainder:
        # Padding bits live only in the final byte of each row.
        tail = packed[:, -1].to(torch.int64)
        if bool(((tail >> remainder) != 0).any()):
            raise ValueError(f"AffineQuant packed {name} has non-zero padding bits.")
    return packed


def _unpack_layout(columns: int, bits: int, nbytes: int, device: torch.device):
    indices = torch.arange(columns, dtype=torch.int64, device=device)
    start = indices * bits
    byte_index = start // 8
    shift = (start % 8).to(torch.int32)
    needs_high = (shift + bits) > 8
    next_index = (byte_index + 1).clamp(max=nbytes - 1)
    has_next = needs_high & ((byte_index + 1) < nbytes)
    return byte_index, next_index, shift, has_next, needs_high


def _unpack_chunk(
    packed: torch.Tensor,
    columns: int,
    bits: int,
    layout,
) -> torch.Tensor:
    """Unpack one packed-row chunk into int32 codes."""

    byte_index, next_index, shift, has_next, _ = layout
    integers = packed.to(torch.int32)
    low = integers[:, byte_index]
    if bool(has_next.any()):
        high = integers[:, next_index]
        if not bool(has_next.all()):
            high.masked_fill_(~has_next, 0)
        del integers
        high.bitwise_left_shift_(8)
        low.bitwise_or_(high)
        del high
    else:
        del integers
    low.bitwise_right_shift_(shift)
    low.bitwise_and_((1 << bits) - 1)
    return low


def _unpack_stream(packed: torch.Tensor, columns: int, bits: int) -> torch.Tensor:
    device = packed.device
    rows = int(packed.shape[0])
    nbytes = int(packed.shape[1])
    layout = _unpack_layout(columns, bits, nbytes, device)
    codes = torch.empty((rows, columns), dtype=torch.int64, device=device)
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        low = _unpack_chunk(packed[start_row:stop_row], columns, bits, layout)
        codes[start_row:stop_row] = low
        del low
    return codes


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes ``[rows, columns]`` into a low-bit-first byte stream."""

    bits = validate_bits(bits)
    values = _validate_code_values(codes, bits, "codes")
    return _pack_stream(values, int(values.shape[1]), bits)


def unpack_codes(packed: torch.Tensor, rows: int, columns: int, bits: int) -> torch.Tensor:
    """Unpack a code byte stream into ``int64`` codes ``[rows, columns]``."""

    bits = validate_bits(bits)
    rows = _validate_positive_int(rows, "rows")
    columns = _validate_positive_int(columns, "columns")
    _validate_packed(packed, rows, columns, bits, "codes")
    return _unpack_stream(packed, columns, bits)


def pack_values(values: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack zero-point integers using the same low-bit-first stream layout."""

    bits = validate_bits(bits)
    integers = _validate_code_values(values, bits, "zero points")
    return _pack_stream(integers, int(integers.shape[1]), bits)


def unpack_values(packed: torch.Tensor, rows: int, count: int, bits: int) -> torch.Tensor:
    """Unpack a zero-point byte stream into ``int64`` values ``[rows, count]``."""

    bits = validate_bits(bits)
    rows = _validate_positive_int(rows, "rows")
    count = _validate_positive_int(count, "count")
    _validate_packed(packed, rows, count, bits, "zero points")
    return _unpack_stream(packed, count, bits)


def _readback_fp16_scale(scale: torch.Tensor, label: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Clamp an FP32 scale, store it as FP16, and read the stored value back."""

    clamped = scale.clamp(min=_MIN_SCALE, max=_MAX_SCALE)
    stored = clamped.to(torch.float16)
    readback = stored.to(torch.float32)
    if (
        not bool(torch.isfinite(stored).all())
        or not bool(torch.isfinite(readback).all())
        or bool((readback <= 0).any())
    ):
        raise ValueError(f"AffineQuant {label} has a non-finite or zero FP16 scale.")
    return stored, readback


def _check_weight_finite(weight: torch.Tensor) -> None:
    """Reject non-finite source values or FP32 overflow in bounded row chunks."""

    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        chunk = weight[start_row:stop_row]
        if weight.dtype == torch.float64:
            chunk = chunk.to(torch.float32)
        if not bool(torch.isfinite(chunk).all()):
            raise ValueError("AffineQuant weight contains non-finite values.")


@torch.no_grad()
def encode_weight(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size,
    sym: bool,
    clipping_bounds: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    return_decoded: bool = True,
) -> AffineQuantGrid:
    """Encode ``weight`` ``[out_features, in_features]`` onto the FP16 grid.

    Scales are rounded to FP16 and read back before the zero points and codes
    are selected. Symmetric grids use the fixed zero point
    ``2**(bits - 1) - 1``; asymmetric grids use a zero-inclusive range and store
    the rounded zero point in a separate packed stream. The optional LWC
    bounds set the grid; codes are selected from the original weight values.
    """

    bits = validate_bits(bits)
    group_size = validate_group_size(group_size)
    sym = _validate_sym(sym)
    if not isinstance(weight, torch.Tensor):
        raise ValueError("AffineQuant weight must be a torch.Tensor.")
    if weight.ndim != 2:
        raise ValueError(f"AffineQuant weight must be two-dimensional, got shape {tuple(weight.shape)}.")
    if weight.shape[0] <= 0 or weight.shape[1] <= 0:
        raise ValueError(f"AffineQuant weight must have positive dimensions, got {tuple(weight.shape)}.")
    if not weight.is_floating_point():
        raise ValueError(f"AffineQuant weight must be a floating-point tensor, got {weight.dtype}.")
    if not isinstance(return_decoded, bool):
        raise ValueError(f"AffineQuant return_decoded must be a bool, got {return_decoded!r}.")

    device = weight.device
    rows = int(weight.shape[0])
    columns = int(weight.shape[1])
    _check_weight_finite(weight)
    widths = group_widths(columns, group_size)
    groups = len(widths)
    if clipping_bounds is not None:
        lower, upper = (bound.to(device=device, dtype=torch.float32) for bound in clipping_bounds)
        if lower.shape != (rows, groups) or upper.shape != (rows, groups):
            raise ValueError("AffineQuant clipping bounds must have shape [out_features, groups].")
        if not bool((torch.isfinite(lower) & torch.isfinite(upper)).all()):
            raise ValueError("AffineQuant clipping bounds must be finite.")
    max_code = (1 << bits) - 1
    zero_fixed = (1 << (bits - 1)) - 1

    step = columns if group_size is None or group_size <= 0 or group_size >= columns else int(group_size)
    full_groups, remainder = divmod(columns, step)
    scales = torch.empty((rows, groups), dtype=torch.float16, device=device)
    zeros_values = None
    if not sym:
        zeros_values = torch.empty((rows, groups), dtype=torch.int64, device=device)
    packed_codes = torch.empty((rows, packed_bytes(columns, bits)), dtype=torch.uint8, device=device)
    zeros_packed = None
    if not sym:
        zeros_packed = torch.empty((rows, packed_zero_bytes(groups, bits)), dtype=torch.uint8, device=device)
    decoded = torch.empty((rows, columns), dtype=torch.float32, device=device) if return_decoded else None

    pack_layout = _pack_layout(columns, bits, device)
    zero_layout = None if sym else _pack_layout(groups, bits, device)
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        chunk_rows = stop_row - start_row
        work = weight[start_row:stop_row].detach().to(dtype=torch.float32)
        if clipping_bounds is None:
            lows = []
            highs = []
            if full_groups:
                grouped = work[:, : full_groups * step].reshape(chunk_rows, full_groups, step)
                lows.append(grouped.amin(dim=2))
                highs.append(grouped.amax(dim=2))
            if remainder:
                tail = work[:, full_groups * step :]
                lows.append(tail.amin(dim=1, keepdim=True))
                highs.append(tail.amax(dim=1, keepdim=True))
            low_all = lows[0] if len(lows) == 1 else torch.cat(lows, dim=1)
            high_all = highs[0] if len(highs) == 1 else torch.cat(highs, dim=1)
        else:
            low_all = lower[start_row:stop_row]
            high_all = upper[start_row:stop_row]
        codes = torch.empty((chunk_rows, columns), dtype=torch.uint8, device=device)
        chunk_zeros = zeros_values[start_row:stop_row] if not sym else None
        if sym:
            maxabs = torch.maximum(low_all.abs(), high_all.abs())
            is_zero = maxabs == 0
            raw = torch.where(
                is_zero,
                torch.ones_like(maxabs),
                maxabs / float(zero_fixed),
            )
            stored, readback = _readback_fp16_scale(raw, "group scale")
            zero_float = None
        else:
            low = low_all.clamp(max=0)
            high = high_all.clamp(min=0)
            span = high - low
            is_zero = span == 0
            raw = torch.where(
                is_zero,
                torch.ones_like(span),
                span / float(max_code),
            )
            stored, readback = _readback_fp16_scale(raw, "group scale")
            if bits == 8:
                # A subnormal FP16 scale can round down far enough to push a
                # one-sided 8-bit group's zero point past 255. Round up only
                # for those groups, preserving rejection above the scale cap.
                needs_larger = (raw <= _MAX_SCALE) & (torch.round(-low / readback) > max_code)
                stored = torch.where(
                    needs_larger,
                    torch.nextafter(stored, torch.full_like(stored, torch.inf)),
                    stored,
                )
                readback = stored.float()
            zero_float = torch.round((-low / readback).clamp(min=-float(_MAX_ZERO_POINT), max=float(_MAX_ZERO_POINT)))
            bad = (zero_float < 0) | (zero_float > max_code)
            if bool(bad.any()):
                group_index = int(torch.nonzero(bad.any(dim=0), as_tuple=False)[0])
                raise ValueError(f"AffineQuant zero point out of range for group {group_index}.")
            chunk_zeros.copy_(zero_float.to(torch.int64))
        scales[start_row:stop_row] = stored
        decoded_offset = float(zero_fixed) if sym else zero_float
        if full_groups:
            end = full_groups * step
            part = work[:, :end].reshape(chunk_rows, full_groups, step)
            scale_view = readback[:, :full_groups].unsqueeze(2)
            if sym:
                offset_view = zero_fixed
            else:
                offset_view = zero_float[:, :full_groups].unsqueeze(2)
            group_codes = (torch.round(part / scale_view) + offset_view).clamp(0, max_code).to(torch.uint8)
            codes[:, :end] = group_codes.reshape(chunk_rows, end)
            if sym:
                if decoded is not None:
                    decoded_part = readback[:, :full_groups].unsqueeze(2) * (
                        group_codes.to(torch.float32) - decoded_offset
                    )
                    decoded[start_row:stop_row, :end] = decoded_part.reshape(chunk_rows, end)
                    del decoded_part
            else:
                if decoded is not None:
                    decoded_part = readback[:, :full_groups].unsqueeze(2) * (
                        group_codes.to(torch.float32) - zero_float[:, :full_groups].unsqueeze(2)
                    )
                    decoded[start_row:stop_row, :end] = decoded_part.reshape(chunk_rows, end)
                    del decoded_part
        if remainder:
            end = full_groups * step
            part = work[:, end:]
            scale_tail = readback[:, full_groups : full_groups + 1]
            if sym:
                offset_tail = zero_fixed
            else:
                offset_tail = zero_float[:, full_groups : full_groups + 1]
            group_codes_tail = (torch.round(part / scale_tail) + offset_tail).clamp(0, max_code).to(torch.uint8)
            codes[:, end:] = group_codes_tail
            if decoded is not None:
                if sym:
                    decoded_tail = scale_tail * (group_codes_tail.to(torch.float32) - decoded_offset)
                else:
                    decoded_tail = scale_tail * (
                        group_codes_tail.to(torch.float32) - zero_float[:, full_groups : full_groups + 1]
                    )
                decoded[start_row:stop_row, end:] = decoded_tail
                del decoded_tail
        _pack_into(codes, packed_codes[start_row:stop_row], columns, bits, pack_layout)
        if not sym:
            _pack_into(chunk_zeros, zeros_packed[start_row:stop_row], groups, bits, zero_layout)
        del work, codes

    return AffineQuantGrid(
        scales=scales,
        zeros_packed=zeros_packed,
        zeros_values=zeros_values,
        codes=packed_codes,
        decoded=decoded,
    )


def validate_tensors(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros_packed: Optional[torch.Tensor],
    *,
    in_features: int,
    out_features: int,
    group_size,
    bits: int,
    sym=None,
    sim=None,
) -> None:
    """Validate packed codes, FP16 scales, and optional packed zero points.

    ``sim`` is accepted as an alias for ``sym`` so callers with either keyword
    spelling share one validator; conflicting values are rejected.
    """

    bits = validate_bits(bits)
    group_size = validate_group_size(group_size)
    in_features = _validate_positive_int(in_features, "in_features")
    out_features = _validate_positive_int(out_features, "out_features")
    if sym is None:
        if sim is None:
            raise ValueError("AffineQuant validate_tensors requires `sym`.")
        sym = _validate_sym(sim)
    else:
        sym = _validate_sym(sym)
        if sim is not None and _validate_sym(sim) != sym:
            raise ValueError("AffineQuant `sim` and `sym` disagree.")

    _validate_packed(codes, out_features, in_features, bits, "codes")

    groups = group_count(in_features, group_size)
    if not isinstance(scales, torch.Tensor):
        raise ValueError("AffineQuant scales must be a torch.Tensor.")
    if tuple(scales.shape) != (out_features, groups):
        raise ValueError(f"AffineQuant scales must have shape {(out_features, groups)}, got {tuple(scales.shape)}.")
    if scales.dtype != torch.float16:
        raise ValueError(f"AffineQuant scales must be float16, got {scales.dtype}.")
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("AffineQuant scales contain non-finite values.")
    if bool((scales <= 0).any()):
        raise ValueError("AffineQuant scales must be positive.")

    if sym:
        if zeros_packed is not None:
            raise ValueError("AffineQuant symmetric storage must not carry zero points.")
        return

    if zeros_packed is None:
        raise ValueError("AffineQuant asymmetric storage requires zero points.")
    _validate_packed(zeros_packed, out_features, groups, bits, "zero points")


def decode_weight(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros_packed: Optional[torch.Tensor],
    *,
    in_features: int,
    group_size,
    bits: int,
    sym: bool,
    dtype: torch.dtype = torch.float32,
    validate: bool = True,
) -> torch.Tensor:
    """Decode packed AffineQuant codes into weights ``[rows, in_features]``."""

    bits = validate_bits(bits)
    group_size = validate_group_size(group_size)
    in_features = _validate_positive_int(in_features, "in_features")
    sym = _validate_sym(sym)
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"Unsupported AffineQuant decode dtype {dtype}.")
    if not isinstance(validate, bool):
        raise ValueError(f"AffineQuant validate must be a bool, got {validate!r}.")
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
        raise ValueError("AffineQuant packed codes must be a two-dimensional tensor.")
    rows = int(codes.shape[0])
    if rows <= 0:
        raise ValueError("AffineQuant packed codes must have at least one row.")
    groups = group_count(in_features, group_size)

    if validate:
        validate_tensors(
            codes,
            scales,
            zeros_packed,
            in_features=in_features,
            out_features=rows,
            group_size=group_size,
            bits=bits,
            sym=sym,
        )
    else:
        _validate_packed(codes, rows, in_features, bits, "codes")
        if not isinstance(scales, torch.Tensor):
            raise ValueError("AffineQuant scales must be a torch.Tensor.")
        if tuple(scales.shape) != (rows, groups) or scales.dtype != torch.float16:
            raise ValueError(f"AffineQuant scales must be float16 with shape {(rows, groups)}.")
        if sym and zeros_packed is not None:
            raise ValueError("AffineQuant symmetric storage must not carry zero points.")
        if not sym:
            if zeros_packed is None:
                raise ValueError("AffineQuant asymmetric storage requires zero points.")
            _validate_packed(zeros_packed, rows, groups, bits, "zero points")

    device = codes.device
    rows = int(codes.shape[0])
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    step = in_features if group_size is None or group_size <= 0 or group_size >= in_features else int(group_size)
    full_groups, remainder = divmod(in_features, step)
    layout = _unpack_layout(in_features, bits, int(codes.shape[1]), device)
    zero_layout = None
    if not sym:
        zero_layout = _unpack_layout(groups, bits, int(zeros_packed.shape[1]), device)
    decoded = torch.empty((rows, in_features), dtype=dtype, device=device)
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, in_features))
    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        unpacked = _unpack_chunk(codes[start_row:stop_row], in_features, bits, layout)
        scale_chunk = scales[start_row:stop_row].to(device=device, dtype=work_dtype)
        if sym:
            zero_fixed = float((1 << (bits - 1)) - 1)
            zero_chunk = None
        else:
            zero_chunk = _unpack_chunk(zeros_packed[start_row:stop_row], groups, bits, zero_layout).to(work_dtype)
        chunk_rows = stop_row - start_row
        if full_groups:
            width = full_groups * step
            codes_view = unpacked[:, :width].reshape(chunk_rows, full_groups, step)
            scaled = codes_view.to(work_dtype)
            scales_view = scale_chunk[:, :full_groups].unsqueeze(2)
            if sym:
                decoded_full = scales_view * (scaled - zero_fixed)
            else:
                decoded_full = scales_view * (scaled - zero_chunk[:, :full_groups].unsqueeze(2))
            decoded[start_row:stop_row, :width] = decoded_full.reshape(chunk_rows, width)
            del codes_view, scaled, scales_view, decoded_full
        if remainder:
            start = full_groups * step
            stop = start + remainder
            if sym:
                decoded_tail = scale_chunk[:, full_groups : full_groups + 1] * (
                    unpacked[:, start:stop].to(work_dtype) - zero_fixed
                )
            else:
                decoded_tail = scale_chunk[:, full_groups : full_groups + 1] * (
                    unpacked[:, start:stop].to(work_dtype) - zero_chunk[:, full_groups : full_groups + 1]
                )
            decoded[start_row:stop_row, start:stop] = decoded_tail
            del decoded_tail
        del unpacked, scale_chunk
    return decoded
