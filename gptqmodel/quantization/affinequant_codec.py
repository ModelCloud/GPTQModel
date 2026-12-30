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
_CHUNK_ELEMENTS = 1 << 22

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
    inverse_bytes = _validate_nonnegative_int(inverse_bytes, "inverse_bytes")
    shift_bytes = _validate_nonnegative_int(shift_bytes, "shift_bytes")
    bias_bytes = _validate_nonnegative_int(bias_bytes, "bias_bytes")

    total = payload_bytes(out_features, in_features, group_size, bits, sym)
    if include_inverse:
        total += in_features * in_features * inverse_bytes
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
    decoded: torch.Tensor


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


def _pack_stream(values: torch.Tensor, columns: int, bits: int) -> torch.Tensor:
    """Pack integer values row-major, low bits first, into uint8 bytes."""

    rows = int(values.shape[0])
    out_bytes = (columns * bits + 7) // 8
    device = values.device
    out = torch.empty((rows, out_bytes), dtype=torch.uint8, device=device)
    indices = torch.arange(columns, dtype=torch.int64, device=device)
    start = indices * bits
    byte_index = start // 8
    shift = start % 8
    has_high = (byte_index + 1) < out_bytes
    any_high = bool(has_high.any())
    if any_high:
        high_columns = byte_index[has_high] + 1
        count = int(has_high.sum())
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        chunk_rows = stop_row - start_row
        chunk = values[start_row:stop_row].to(torch.int64)
        shifted = chunk << shift
        low = shifted & 0xFF
        high = (shifted >> 8) & 0xFF
        buffer = torch.zeros((chunk_rows, out_bytes), dtype=torch.int64, device=device)
        buffer.scatter_add_(
            1,
            byte_index.unsqueeze(0).expand(chunk_rows, columns),
            low,
        )
        if any_high:
            buffer.scatter_add_(
                1,
                high_columns.unsqueeze(0).expand(chunk_rows, count),
                high[:, has_high],
            )
        out[start_row:stop_row] = buffer.to(torch.uint8)
    return out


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
        integers = packed.to(torch.int64)
        if bool(((integers[:, -1] >> remainder) != 0).any()):
            raise ValueError(f"AffineQuant packed {name} has non-zero padding bits.")
    return packed


def _unpack_stream(packed: torch.Tensor, columns: int, bits: int) -> torch.Tensor:
    device = packed.device
    rows = int(packed.shape[0])
    nbytes = int(packed.shape[1])
    indices = torch.arange(columns, dtype=torch.int64, device=device)
    start = indices * bits
    byte_index = start // 8
    shift = start % 8
    next_index = (byte_index + 1).clamp(max=nbytes - 1)
    has_next = (byte_index + 1) < nbytes
    mask = (1 << bits) - 1
    codes = torch.empty((rows, columns), dtype=torch.int64, device=device)
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        integers = packed[start_row:stop_row].to(torch.int64)
        low = integers[:, byte_index]
        high = integers[:, next_index]
        high = torch.where(
            has_next.unsqueeze(0),
            high,
            torch.zeros_like(high),
        )
        window = low | (high << 8)
        codes[start_row:stop_row] = (window >> shift) & mask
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


@torch.no_grad()
def encode_weight(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size,
    sym: bool,
    clipping_bounds: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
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

    device = weight.device
    work = weight.detach().to(dtype=torch.float32)
    if not bool(torch.isfinite(work).all()):
        raise ValueError("AffineQuant weight contains non-finite values.")

    rows = int(work.shape[0])
    columns = int(work.shape[1])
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

    scales = torch.empty((rows, groups), dtype=torch.float16, device=device)
    codes = torch.empty((rows, columns), dtype=torch.int16, device=device)
    zeros_values = None
    if not sym:
        zeros_values = torch.empty((rows, groups), dtype=torch.int64, device=device)

    start = 0
    for group_index, width in enumerate(widths):
        part = work[:, start : start + width]
        if clipping_bounds is None:
            low, high = part.amin(dim=1), part.amax(dim=1)
        else:
            low, high = lower[:, group_index], upper[:, group_index]
        if sym:
            maxabs = torch.maximum(low.abs(), high.abs())
            is_zero = maxabs == 0
            raw = torch.where(
                is_zero,
                torch.ones_like(maxabs),
                maxabs / float(zero_fixed),
            )
            stored, readback = _readback_fp16_scale(raw, f"group {group_index} scale")
            scales[:, group_index] = stored
            offset = zero_fixed
        else:
            low, high = low.clamp(max=0), high.clamp(min=0)
            span = high - low
            is_zero = span == 0
            raw = torch.where(
                is_zero,
                torch.ones_like(span),
                span / float(max_code),
            )
            stored, readback = _readback_fp16_scale(raw, f"group {group_index} scale")
            if bits == 8:
                # A subnormal FP16 scale can round down far enough to push a
                # one-sided 8-bit group's zero point past 255. Round up only
                # for those groups, preserving rejection above the scale cap.
                needs_larger = (raw <= _MAX_SCALE) & (torch.round(-low / readback) > max_code)
                stored = torch.where(needs_larger, torch.nextafter(stored, torch.full_like(stored, torch.inf)), stored)
                readback = stored.float()
            scales[:, group_index] = stored
            zero_float = torch.round((-low / readback).clamp(min=-float(_MAX_ZERO_POINT), max=float(_MAX_ZERO_POINT)))
            if bool((zero_float < 0).any()) or bool((zero_float > max_code).any()):
                raise ValueError(f"AffineQuant zero point out of range for group {group_index}.")
            zero = zero_float.to(torch.int64)
            zeros_values[:, group_index] = zero
            offset = zero_float.unsqueeze(1)
        group_codes = (torch.round(part / readback.unsqueeze(1)) + offset).clamp(0, max_code)
        codes[:, start : start + width] = group_codes.to(codes.dtype)
        start += width

    packed_codes = pack_codes(codes, bits)
    zeros_packed = None if sym else pack_values(zeros_values, bits)

    step = columns if group_size is None or group_size <= 0 else group_size
    group_of_column = torch.arange(columns, dtype=torch.int64, device=device) // step
    scale_columns = scales.to(torch.float32)[:, group_of_column]
    if sym:
        decoded = scale_columns * (codes.to(torch.float32) - float(zero_fixed))
    else:
        zero_columns = zeros_values[:, group_of_column].to(torch.float32)
        decoded = scale_columns * (codes.to(torch.float32) - zero_columns)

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
    unpacked = _unpack_stream(codes, in_features, bits)
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    step = in_features if group_size is None or group_size <= 0 else group_size
    group_of_column = torch.arange(in_features, dtype=torch.int64, device=device) // step
    scale_columns = scales.to(device=device, dtype=work_dtype)[:, group_of_column]
    if sym:
        zero_fixed = float((1 << (bits - 1)) - 1)
        decoded = scale_columns * (unpacked.to(work_dtype) - zero_fixed)
    else:
        zeros_work = zeros_packed.to(device=device)
        zero_values = _unpack_stream(zeros_work, groups, bits)
        zero_columns = zero_values.to(work_dtype)[:, group_of_column]
        decoded = scale_columns * (unpacked.to(work_dtype) - zero_columns)
    return decoded.to(dtype)
