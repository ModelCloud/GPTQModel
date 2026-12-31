# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed codec for FlatQuant (layout ``flatquant-v1``).

The layout stores symmetric per-output-row, per-group weight codes, one FP16
scale per group, the FP16 Kronecker factors and channel scales, the FP16
activation clipping factors, and an optional FP32 folded bias.  Packed codes
are stored row-major, low-bit-first, in unsigned form offset by
``2**(bits - 1)``.

This module is self-contained: it implements only the storage and
quantization arithmetic and has no dependency on the reference repository.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


LAYOUT_ID = "flatquant-v1"
LAYOUT_VERSION = LAYOUT_ID
SUPPORTED_BITS = (2, 3, 4, 8)
SUPPORTED_ACT_BITS = (2, 3, 4, 8, 16)

_MIN_SCALE = 1e-5
_INTEGER_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_CHUNK_ELEMENTS = 1 << 20

__all__ = [
    "LAYOUT_ID",
    "LAYOUT_VERSION",
    "SUPPORTED_BITS",
    "SUPPORTED_ACT_BITS",
    "FlatQuantGrid",
    "validate_bits",
    "validate_act_bits",
    "validate_group_size",
    "group_widths",
    "group_count",
    "packed_bytes",
    "payload_bytes",
    "stored_bpw",
    "pack_codes",
    "unpack_codes",
    "encode_weight",
    "decode_weight",
    "validate_tensors",
]


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"FlatQuant {name} must be a positive integer, got {value!r}.")
    return int(value)


def validate_bits(bits) -> int:
    """Validate and return a supported FlatQuant weight bit width."""

    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(f"FlatQuant bits must be one of {SUPPORTED_BITS}, got {bits!r}.")
    return int(bits)


def validate_act_bits(a_bits) -> int:
    """Validate and return a supported FlatQuant activation bit width."""

    if isinstance(a_bits, bool) or not isinstance(a_bits, int) or a_bits not in SUPPORTED_ACT_BITS:
        raise ValueError(f"FlatQuant activation bits must be one of {SUPPORTED_ACT_BITS}, got {a_bits!r}.")
    return int(a_bits)


def validate_group_size(group_size) -> int:
    """Normalize ``None`` to ungrouped and validate the group size."""

    if group_size is None:
        return -1
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(f"FlatQuant group_size must be None, -1, or a positive integer, got {group_size!r}.")
    if group_size == 0 or group_size < -1:
        raise ValueError(f"FlatQuant group_size must be None, -1, or a positive integer, got {group_size!r}.")
    return int(group_size)


def group_widths(in_features: int, group_size) -> tuple[int, ...]:
    """Return the number of input columns in each contiguous group."""

    in_features = _validate_positive_int(in_features, "in_features")
    group_size = validate_group_size(group_size)
    if group_size <= 0 or group_size >= in_features:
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


def _validate_payload_dimensions(
    in_features: int,
    out_features: int,
    group_size,
    bits: int,
    a_bits: int,
    left_size: int,
    right_size: int,
) -> tuple[int, int, int, int, int]:
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    bits = validate_bits(bits)
    a_bits = validate_act_bits(a_bits)
    group_size = validate_group_size(group_size)
    left_size = _validate_positive_int(left_size, "left_size")
    right_size = _validate_positive_int(right_size, "right_size")
    if left_size * right_size != in_features:
        raise ValueError(
            "FlatQuant left_size and right_size must multiply to in_features "
            f"({left_size} * {right_size} != {in_features})."
        )
    return out_features, in_features, group_size, bits, a_bits


def payload_bytes(
    out_features: int,
    in_features: int,
    group_size,
    bits: int,
    *,
    left_size: int,
    right_size: int,
    a_bits: int = 16,
    bias: bool = False,
) -> int:
    """Physical payload bytes of one FlatQuant projection."""

    out_features, in_features, group_size, bits, a_bits = _validate_payload_dimensions(
        in_features,
        out_features,
        group_size,
        bits,
        a_bits,
        left_size,
        right_size,
    )
    del a_bits
    if not isinstance(bias, bool):
        raise ValueError(f"FlatQuant bias flag must be a bool, got {bias!r}.")
    groups = group_count(in_features, group_size)
    total = out_features * packed_bytes(in_features, bits)
    total += out_features * groups * 2  # FP16 per-group scales
    total += left_size * left_size * 2  # FP16 left Kronecker factor
    total += right_size * right_size * 2  # FP16 right Kronecker factor
    total += in_features * 2  # FP16 per-channel scaling
    total += 2 * 2  # FP16 activation clipping factors
    if bias:
        total += out_features * 4  # FP32 folded bias
    return total


def stored_bpw(
    out_features: int,
    in_features: int,
    group_size,
    bits: int,
    *,
    left_size: int,
    right_size: int,
    a_bits: int = 16,
    bias: bool = False,
) -> float:
    """Stored bits per weight including all owned metadata."""

    total = payload_bytes(
        out_features,
        in_features,
        group_size,
        bits,
        left_size=left_size,
        right_size=right_size,
        a_bits=a_bits,
        bias=bias,
    )
    return 8.0 * total / (out_features * in_features)


def _validate_code_values(values: torch.Tensor, bits: int, name: str) -> torch.Tensor:
    if not isinstance(values, torch.Tensor):
        raise ValueError(f"FlatQuant {name} must be a torch.Tensor.")
    if values.dtype not in _INTEGER_DTYPES:
        raise ValueError(f"FlatQuant {name} must have an integer dtype, got {values.dtype}.")
    if values.ndim != 2:
        raise ValueError(f"FlatQuant {name} must be two-dimensional, got shape {tuple(values.shape)}.")
    if values.shape[0] <= 0 or values.shape[1] <= 0:
        raise ValueError(f"FlatQuant {name} must have positive dimensions, got {tuple(values.shape)}.")
    upper = 1 << bits
    minimum = int(values.min())
    maximum = int(values.max())
    if minimum < 0 or maximum >= upper:
        raise ValueError(f"FlatQuant {name} values must lie in [0, {upper - 1}] for {bits}-bit storage.")
    return values


def _pack_stream(values: torch.Tensor, columns: int, bits: int) -> torch.Tensor:
    """Pack unsigned integer codes low-bit-first into uint8 rows."""

    rows = int(values.shape[0])
    out_bytes = (columns * bits + 7) // 8
    device = values.device
    out = torch.empty((rows, out_bytes), dtype=torch.uint8, device=device)
    indices = torch.arange(columns, dtype=torch.int64, device=device)
    start = indices * bits
    byte_index = start // 8
    shift = (start % 8).to(torch.int32)
    high_columns = byte_index + 1
    has_high = high_columns < out_bytes
    any_high = bool(has_high.any())
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        chunk_rows = stop_row - start_row
        chunk = values[start_row:stop_row].to(torch.int32)
        shifted = chunk << shift.unsqueeze(0)
        low = shifted & 0xFF
        buffer = torch.zeros((chunk_rows, out_bytes), dtype=torch.int32, device=device)
        buffer.scatter_add_(
            1,
            byte_index.unsqueeze(0).expand(chunk_rows, columns),
            low,
        )
        if any_high:
            high = (shifted >> 8) & 0xFF
            selected = high_columns[has_high]
            buffer.scatter_add_(
                1,
                selected.unsqueeze(0).expand(chunk_rows, int(selected.numel())),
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
        raise ValueError(f"FlatQuant packed {name} must be a torch.Tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError(f"FlatQuant packed {name} must have dtype uint8, got {packed.dtype}.")
    if packed.ndim != 2:
        raise ValueError(f"FlatQuant packed {name} must be two-dimensional, got shape {tuple(packed.shape)}.")
    expected = (rows, (columns * bits + 7) // 8)
    if tuple(packed.shape) != expected:
        raise ValueError(f"FlatQuant packed {name} must have shape {expected}, got {tuple(packed.shape)}.")
    remainder = (columns * bits) % 8
    if remainder:
        if bool(((packed[:, -1] >> remainder) != 0).any()):
            raise ValueError(f"FlatQuant packed {name} has non-zero padding bits in its last byte.")
    return packed


def _unpack_chunk(packed: torch.Tensor, columns: int, bits: int) -> torch.Tensor:
    """Unpack one packed row chunk into ``int32`` unsigned codes."""

    device = packed.device
    nbytes = int(packed.shape[1])
    indices = torch.arange(columns, dtype=torch.int64, device=device)
    start = indices * bits
    byte_index = start // 8
    shift = (start % 8).to(torch.int32)
    next_index = (byte_index + 1).clamp(max=nbytes - 1)
    mask = (1 << bits) - 1
    integers = packed.to(torch.int32)
    low = integers[:, byte_index]
    high = integers[:, next_index]
    high.mul_(256)
    low.bitwise_or_(high)
    low >>= shift
    low.bitwise_and_(mask)
    return low


def _unpack_stream(packed: torch.Tensor, columns: int, bits: int) -> torch.Tensor:
    device = packed.device
    rows = int(packed.shape[0])
    codes = torch.empty((rows, columns), dtype=torch.int64, device=device)
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))
    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        codes[start_row:stop_row] = _unpack_chunk(packed[start_row:stop_row], columns, bits)
    return codes


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned integer codes ``[rows, columns]`` low-bit-first."""

    bits = validate_bits(bits)
    values = _validate_code_values(codes, bits, "codes")
    return _pack_stream(values, int(values.shape[1]), bits)


def unpack_codes(packed: torch.Tensor, rows: int, columns: int, bits: int) -> torch.Tensor:
    """Unpack a code byte stream into ``int64`` unsigned codes ``[rows, columns]``."""

    bits = validate_bits(bits)
    rows = _validate_positive_int(rows, "rows")
    columns = _validate_positive_int(columns, "columns")
    _validate_packed(packed, rows, columns, bits, "codes")
    return _unpack_stream(packed, columns, bits)


@dataclass
class FlatQuantGrid:
    """Encoded symmetric FlatQuant weight grid for one projection."""

    scales: torch.Tensor
    codes: torch.Tensor
    decoded: torch.Tensor


def _readback_fp16_scale(scale: torch.Tensor, label: str) -> tuple[torch.Tensor, torch.Tensor]:
    stored = scale.to(torch.float16)
    if not bool(torch.isfinite(stored).all()) or not bool((stored > 0).all()):
        raise ValueError(f"FlatQuant {label} must be a finite positive FP16 scale.")
    return stored, stored.to(torch.float32)


@torch.no_grad()
def encode_weight(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size,
) -> FlatQuantGrid:
    """Encode a ``[out, in]`` weight on symmetric per-group FP16 grids."""

    bits = validate_bits(bits)
    group_size = validate_group_size(group_size)
    if not isinstance(weight, torch.Tensor):
        raise ValueError("FlatQuant weight must be a torch.Tensor.")
    if weight.ndim != 2:
        raise ValueError(f"FlatQuant weight must be two-dimensional, got shape {tuple(weight.shape)}.")
    if weight.shape[0] <= 0 or weight.shape[1] <= 0:
        raise ValueError(f"FlatQuant weight must have positive dimensions, got {tuple(weight.shape)}.")
    if not weight.is_floating_point():
        raise ValueError(f"FlatQuant weight must be floating point, got dtype {weight.dtype}.")
    device = weight.device
    work = weight.detach().to(dtype=torch.float32)
    if not bool(torch.isfinite(work).all()):
        raise ValueError("FlatQuant weight contains non-finite values.")

    rows, columns = int(work.shape[0]), int(work.shape[1])
    widths = group_widths(columns, group_size)
    groups = len(widths)
    qmax = (1 << (bits - 1)) - 1
    lower = -(qmax + 1)
    offset = 1 << (bits - 1)

    scales = torch.empty((rows, groups), dtype=torch.float16, device=device)
    codes = torch.empty((rows, columns), dtype=torch.uint8, device=device)
    decoded = torch.empty((rows, columns), dtype=torch.float32, device=device)
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, columns))

    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        work_chunk = work[start_row:stop_row]
        code_chunk = codes[start_row:stop_row]
        decoded_chunk = decoded[start_row:stop_row]
        start = 0
        for group_index, width in enumerate(widths):
            stop = start + width
            part = work_chunk[:, start:stop]
            peak = part.abs().amax(dim=1)
            raw = torch.clamp(peak, min=_MIN_SCALE) / float(qmax)
            stored, readback = _readback_fp16_scale(raw, f"group {group_index} scale")
            scales[start_row:stop_row, group_index] = stored
            signed = torch.round(part / readback.unsqueeze(1)).clamp(lower, qmax)
            decoded_chunk[:, start:stop] = signed * readback.unsqueeze(1)
            code_chunk[:, start:stop] = (signed + float(offset)).to(torch.uint8)
            start = stop

    packed = pack_codes(codes, bits)
    return FlatQuantGrid(scales=scales, codes=packed, decoded=decoded)


def validate_tensors(
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    group_size,
    bits: int,
) -> None:
    """Validate packed codes and FP16 per-group scales."""

    bits = validate_bits(bits)
    group_size = validate_group_size(group_size)
    in_features = _validate_positive_int(in_features, "in_features")
    out_features = _validate_positive_int(out_features, "out_features")
    _validate_packed(codes, out_features, in_features, bits, "codes")
    groups = group_count(in_features, group_size)
    if not isinstance(scales, torch.Tensor):
        raise ValueError("FlatQuant scales must be a torch.Tensor.")
    if scales.dtype != torch.float16:
        raise ValueError(f"FlatQuant scales must be float16, got {scales.dtype}.")
    if tuple(scales.shape) != (out_features, groups):
        raise ValueError(f"FlatQuant scales must have shape {(out_features, groups)}, got {tuple(scales.shape)}.")
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("FlatQuant scales contain non-finite values.")
    if bool((scales <= 0).any()):
        raise ValueError("FlatQuant scales must be positive.")


def decode_weight(
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    in_features: int,
    group_size,
    bits: int,
    dtype: torch.dtype = torch.float32,
    validate: bool = True,
) -> torch.Tensor:
    """Decode packed symmetric codes into ``[rows, in_features]`` weights."""

    bits = validate_bits(bits)
    group_size = validate_group_size(group_size)
    in_features = _validate_positive_int(in_features, "in_features")
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"Unsupported FlatQuant decode dtype {dtype}.")
    if not isinstance(validate, bool):
        raise ValueError(f"FlatQuant validate must be a bool, got {validate!r}.")
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
        raise ValueError("FlatQuant packed codes must be a two-dimensional tensor.")
    rows = int(codes.shape[0])
    if rows <= 0:
        raise ValueError("FlatQuant packed codes must have at least one row.")
    groups = group_count(in_features, group_size)
    if validate:
        validate_tensors(
            codes,
            scales,
            in_features=in_features,
            out_features=rows,
            group_size=group_size,
            bits=bits,
        )
    else:
        _validate_packed(codes, rows, in_features, bits, "codes")
        if not isinstance(scales, torch.Tensor):
            raise ValueError("FlatQuant scales must be a torch.Tensor.")
        if tuple(scales.shape) != (rows, groups):
            raise ValueError(f"FlatQuant scales must have shape {(rows, groups)}, got {tuple(scales.shape)}.")

    device = codes.device
    step = in_features if group_size <= 0 or group_size >= in_features else int(group_size)
    group_of_column = torch.arange(in_features, dtype=torch.int64, device=device) // step
    offset = 1 << (bits - 1)
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    out = torch.empty((rows, in_features), dtype=dtype, device=device)
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // max(1, in_features))
    for start_row in range(0, rows, rows_per_chunk):
        stop_row = min(start_row + rows_per_chunk, rows)
        unpacked = _unpack_chunk(codes[start_row:stop_row], in_features, bits)
        signed = (unpacked - offset).to(work_dtype)
        scale_columns = scales[start_row:stop_row].to(work_dtype)[:, group_of_column]
        decoded = signed * scale_columns
        out[start_row:stop_row] = decoded.to(dtype)
    return out
