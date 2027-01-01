# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed affine codec for CDQuant (layout ``cdquant-affine-v1``).

The stream stores one unsigned ``c``-bit code per input column, in increasing
input-index order, low bits first, row-major.  Codes continue across byte
boundaries without padding; the unused high bits of the final byte are zero.
Scales and offsets are FP16 row-major tensors with one entry per group.
"""

from __future__ import annotations

import math
from math import gcd

import torch


LAYOUT_ID = "cdquant-affine-v1"
LAYOUT_VERSION = 1
SUPPORTED_BITS = (2, 3, 4)

# Backwards-compatible names used by the quantizer and config modules.
CDQUANT_LAYOUT_VERSION = LAYOUT_ID
CDQUANT_BITS = SUPPORTED_BITS

_UNSET = object()

# Bound on the int32 codec work plane materialized for one row chunk.
_CODEC_ROW_ELEMENT_BUDGET = 4_000_000
# Bound on the decoded output elements materialized for one decode row chunk.
_DECODE_ROW_ELEMENT_BUDGET = 4_000_000


def _validate_bits(bits) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(f"CDQuant bits must be one of {SUPPORTED_BITS}, got {bits!r}.")
    return bits


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"CDQuant {name} must be a positive integer, got {value!r}.")
    return value


def _validate_group_size(group_size) -> None:
    if group_size is None:
        return
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(
            f"CDQuant group_size must be None or an integer, got {group_size!r}."
        )


def _effective_group_size(in_features: int, group_size) -> int:
    _validate_group_size(group_size)
    if group_size is None or group_size <= 0:
        return in_features
    return int(group_size)


def packed_bytes(width: int, bits: int) -> int:
    width = _validate_positive_int(width, "in_features")
    bits = _validate_bits(bits)
    return (width * bits + 7) // 8


def num_groups(in_features: int, group_size) -> int:
    in_features = _validate_positive_int(in_features, "in_features")
    _validate_group_size(group_size)
    if group_size is None or group_size <= 0:
        return 1
    return math.ceil(in_features / group_size)


def payload_bytes(
    out_features: int,
    in_features: int,
    group_size,
    bits: int,
    *,
    parameter_bytes: int = 4,
) -> int:
    """Physical payload bytes of one projection: codes plus both parameter rows."""

    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    _validate_group_size(group_size)
    bits = _validate_bits(bits)
    if isinstance(parameter_bytes, bool) or not isinstance(parameter_bytes, int) or parameter_bytes < 0:
        raise ValueError("parameter_bytes must be a non-negative integer.")
    groups = num_groups(in_features, group_size)
    return out_features * (packed_bytes(in_features, bits) + groups * parameter_bytes)


def stored_bpw(
    out_features: int,
    in_features: int,
    group_size,
    bits: int,
    *,
    parameter_bytes: int = 4,
) -> float:
    """Stored bits per weight, including packed padding and group metadata."""

    payload = payload_bytes(
        out_features, in_features, group_size, bits,
        parameter_bytes=parameter_bytes,
    )
    return 8.0 * payload / (in_features * out_features)


def _stream_layout(columns: int, bits: int):
    """Return (chunk_codes, bytes_per_chunk, full_chunks, full_bytes)."""

    step = gcd(8, bits)
    codes_per_chunk = 8 // step
    bytes_per_chunk = bits * codes_per_chunk // 8
    chunks = math.ceil(columns / codes_per_chunk)
    return codes_per_chunk, bytes_per_chunk, chunks, chunks * bytes_per_chunk


def _validate_codes_tensor(codes: torch.Tensor, bits: int) -> tuple[int, int]:
    if not isinstance(codes, torch.Tensor):
        raise ValueError("CDQuant codes must be a torch.Tensor.")
    if codes.ndim != 2:
        raise ValueError("CDQuant codes must be a two-dimensional tensor.")
    rows, columns = codes.shape
    if columns <= 0:
        raise ValueError("CDQuant codes must have at least one column.")
    if codes.dtype not in (
        torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
    ):
        raise ValueError("CDQuant codes must be an integer tensor.")
    limit = 1 << bits
    if bool(((codes < 0) | (codes >= limit)).any()):
        raise ValueError(f"CDQuant code out of range for {bits}-bit grid.")
    return int(rows), int(columns)


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes ``[rows, columns]`` into ``uint8`` stream bytes."""

    bits = _validate_bits(bits)
    rows, columns = _validate_codes_tensor(codes, bits)
    nbytes = packed_bytes(columns, bits)
    device = codes.device
    codes_per_chunk, bytes_per_chunk, chunks, full_bytes = _stream_layout(columns, bits)
    padded_columns = chunks * codes_per_chunk
    out = torch.empty((rows, full_bytes), dtype=torch.uint8, device=device)
    row_chunk = max(1, _CODEC_ROW_ELEMENT_BUDGET // max(1, padded_columns))
    for start in range(0, rows, row_chunk):
        stop = min(rows, start + row_chunk)
        chunk_rows = stop - start
        chunk_codes = codes[start:stop]
        if padded_columns != columns:
            padded = torch.zeros(
                (chunk_rows, padded_columns), dtype=torch.int32, device=device
            )
            padded[:, :columns] = chunk_codes
        else:
            padded = chunk_codes.to(torch.int32).reshape(chunk_rows, padded_columns)
        blocks = padded.view(chunk_rows, chunks, codes_per_chunk)
        values = torch.zeros((chunk_rows, chunks), dtype=torch.int32, device=device)
        for index in range(codes_per_chunk):
            values = values | (blocks[:, :, index] << (index * bits))
        chunk_out = out[start:stop].view(chunk_rows, chunks, bytes_per_chunk)
        for byte_index in range(bytes_per_chunk):
            chunk_out[:, :, byte_index] = (
                (values >> (8 * byte_index)) & 0xFF
            ).to(torch.uint8)
        del padded, blocks, values, chunk_out, chunk_codes
    return out[:, :nbytes]


def unpack_codes(
    packed: torch.Tensor,
    out_features: int,
    in_features: int,
    bits: int,
    *,
    check_padding: bool = True,
) -> torch.Tensor:
    """Unpack ``uint8`` stream bytes into ``uint8`` codes ``[rows, columns]``."""

    bits = _validate_bits(bits)
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    if not isinstance(check_padding, bool):
        raise TypeError("check_padding must be a bool.")
    if not isinstance(packed, torch.Tensor):
        raise ValueError("packed codes must be a torch.Tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError(f"packed codes must have dtype uint8, got {packed.dtype}.")
    if packed.ndim != 2:
        raise ValueError(
            f"packed codes must have shape [rows, bytes], got {tuple(packed.shape)}."
        )
    expected = packed_bytes(in_features, bits)
    if packed.shape != (out_features, expected):
        raise ValueError(
            f"packed codes must have shape {(out_features, expected)}, "
            f"got {tuple(packed.shape)}."
        )
    if check_padding:
        _validate_padding(packed, in_features, bits)

    device = packed.device
    codes_per_chunk, bytes_per_chunk, chunks, full_bytes = _stream_layout(in_features, bits)
    mask = (1 << bits) - 1
    out = torch.empty(
        (out_features, chunks * codes_per_chunk), dtype=torch.uint8, device=device
    )
    row_chunk = max(1, _CODEC_ROW_ELEMENT_BUDGET // max(1, full_bytes))
    for start in range(0, out_features, row_chunk):
        stop = min(out_features, start + row_chunk)
        chunk_rows = stop - start
        chunk_packed = packed[start:stop]
        if full_bytes != expected:
            padded = torch.zeros(
                (chunk_rows, full_bytes), dtype=torch.int32, device=device
            )
            padded[:, :expected] = chunk_packed
        else:
            padded = chunk_packed.to(torch.int32)
        blocks = padded.view(chunk_rows, chunks, bytes_per_chunk)
        values = torch.zeros((chunk_rows, chunks), dtype=torch.int32, device=device)
        for byte_index in range(bytes_per_chunk):
            values = values | (blocks[:, :, byte_index] << (8 * byte_index))
        chunk_out = out[start:stop].view(chunk_rows, chunks, codes_per_chunk)
        for index in range(codes_per_chunk):
            chunk_out[:, :, index] = ((values >> (index * bits)) & mask).to(torch.uint8)
        del padded, blocks, values, chunk_out, chunk_packed
    return out[:, :in_features]


def _validate_padding(packed: torch.Tensor, in_features: int, bits: int) -> None:
    remainder = (in_features * bits) % 8
    if remainder and bool((packed[:, -1] >> remainder).any()):
        raise ValueError("CDQuant packed codes have non-zero padding bits.")


def _validate_affine_params(
    packed: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    bits: int,
    group_size,
) -> int:
    bits = _validate_bits(bits)
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    _validate_group_size(group_size)
    if not isinstance(packed, torch.Tensor):
        raise ValueError("packed codes must be a torch.Tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError(f"packed codes must have dtype uint8, got {packed.dtype}.")
    expected = packed_bytes(in_features, bits)
    if packed.ndim != 2 or tuple(packed.shape) != (out_features, expected):
        raise ValueError(
            f"packed codes must have shape {(out_features, expected)}, "
            f"got {tuple(packed.shape) if isinstance(packed.shape, tuple) else packed.shape}."
        )
    groups = num_groups(in_features, group_size)
    _validate_scale_offset_tensors(
        scales, offsets, out_features, groups, packed.device,
        allowed_dtypes=(torch.float16,),
    )
    return groups


def _validate_scale_offset_tensors(
    scales: torch.Tensor,
    offsets: torch.Tensor,
    rows: int,
    groups: int,
    device: torch.device,
    *,
    allowed_dtypes: tuple[torch.dtype, ...],
) -> None:
    for name, tensor in (("scales", scales), ("offsets", offsets)):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"CDQuant {name} must be a torch.Tensor.")
        if tensor.dtype not in allowed_dtypes:
            allowed = "/".join(str(dtype) for dtype in allowed_dtypes)
            raise ValueError(
                f"CDQuant {name} must have dtype {allowed}, got {tensor.dtype}."
            )
        if tuple(tensor.shape) != (rows, groups):
            raise ValueError(
                f"CDQuant {name} must have shape {(rows, groups)}, "
                f"got {tuple(tensor.shape)}."
            )
        if tensor.device != device:
            raise ValueError(f"CDQuant {name} must be on the same device as packed codes.")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"CDQuant {name} contains non-finite values.")
    if not bool((scales > 0).all()):
        raise ValueError("CDQuant scales must be strictly positive.")


def encode_affine(
    weight: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    group_size,
    bits: int,
) -> torch.Tensor:
    """Round an affine grid to ``uint8`` codes with round-half-to-even."""

    bits = _validate_bits(bits)
    _validate_group_size(group_size)
    if not isinstance(weight, torch.Tensor):
        raise ValueError("CDQuant weight must be a torch.Tensor.")
    if weight.ndim != 2:
        raise ValueError("CDQuant weight must be a two-dimensional tensor.")
    rows, columns = weight.shape
    if rows <= 0 or columns <= 0:
        raise ValueError("CDQuant weight must be non-empty.")
    if weight.dtype not in (
        torch.float16, torch.bfloat16, torch.float32, torch.float64
    ):
        raise ValueError(f"CDQuant weight must be a floating tensor, got {weight.dtype}.")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("CDQuant weight contains non-finite values.")
    groups = num_groups(columns, group_size)
    _validate_scale_offset_tensors(
        scales, offsets, rows, groups, weight.device,
        allowed_dtypes=(torch.float16,),
    )
    work_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    work_scales = scales.to(work_dtype)
    work_offsets = offsets.to(work_dtype)
    effective = _effective_group_size(columns, group_size)
    limit = (1 << bits) - 1
    step = min(effective, columns)
    if weight.is_contiguous() and columns % step == 0:
        group_count = columns // step
        ratio = weight.to(work_dtype).view(rows, group_count, step)
        ratio = ratio - work_offsets.view(rows, group_count, 1)
        ratio.div_(work_scales.view(rows, group_count, 1))
        ratio.round_().clamp_(0, limit)
        return ratio.to(torch.uint8).reshape(rows, columns)
    codes = torch.empty((rows, columns), dtype=torch.uint8, device=weight.device)
    row_chunk = max(1, _CODEC_ROW_ELEMENT_BUDGET // max(1, min(effective, columns)))
    for start in range(0, rows, row_chunk):
        stop = min(rows, start + row_chunk)
        for group, group_start in enumerate(range(0, columns, effective)):
            group_stop = min(columns, group_start + effective)
            group_weight = weight[start:stop, group_start:group_stop].to(work_dtype)
            group_scale = work_scales[start:stop, group].unsqueeze(1)
            group_offset = work_offsets[start:stop, group].unsqueeze(1)
            ratio = (group_weight - group_offset) / group_scale
            codes[start:stop, group_start:group_stop] = (
                torch.round(ratio).clamp_(0, limit).to(torch.uint8)
            )
    return codes


def _decode_codes(
    codes: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    in_features: int,
    group_size,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode a row-chunk code plane without expanding the affine parameters."""

    rows = codes.shape[0]
    effective = _effective_group_size(in_features, group_size)
    step = min(effective, in_features)
    if out is None:
        out = torch.empty((rows, in_features), dtype=dtype, device=codes.device)
    out.copy_(codes)
    if in_features % step == 0:
        groups = in_features // step
        view = out.view(rows, groups, step)
        view.mul_(scales.to(dtype).unsqueeze(-1))
        view.add_(offsets.to(dtype).unsqueeze(-1))
        return out
    group_of_col = (
        torch.arange(in_features, device=codes.device, dtype=torch.int64) // effective
    )
    row_chunk = max(1, _DECODE_ROW_ELEMENT_BUDGET // max(1, in_features))
    for start in range(0, rows, row_chunk):
        stop = min(rows, start + row_chunk)
        scale_matrix = scales[start:stop].to(dtype)[:, group_of_col]
        offset_matrix = offsets[start:stop].to(dtype)[:, group_of_col]
        chunk = out[start:stop]
        chunk.mul_(scale_matrix)
        chunk.add_(offset_matrix)
    return out


def _decode_rows(
    packed: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    in_features: int,
    group_size,
    bits: int,
    dtype: torch.dtype,
    rows: int,
) -> torch.Tensor:
    out = torch.empty((rows, in_features), dtype=dtype, device=packed.device)
    row_chunk = max(1, _DECODE_ROW_ELEMENT_BUDGET // max(1, in_features))
    for start in range(0, rows, row_chunk):
        stop = min(rows, start + row_chunk)
        codes = unpack_codes(
            packed[start:stop], stop - start, in_features, bits, check_padding=False
        )
        _decode_codes(
            codes,
            scales[start:stop],
            offsets[start:stop],
            in_features,
            group_size,
            dtype,
            out=out[start:stop],
        )
        del codes
    return out


def decode_affine(
    packed: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    out_features: int,
    in_features: int,
    bits: int,
    group_size,
    *,
    dtype: torch.dtype = torch.float32,
    start=_UNSET,
    stop=_UNSET,
) -> torch.Tensor:
    """Decode affine weights in wide precision for rows ``[start, stop)``."""

    if dtype not in (torch.float32, torch.float64):
        raise ValueError(
            f"CDQuant decode dtype must be float32 or float64, got {dtype!r}."
        )
    _validate_affine_params(
        packed, scales, offsets,
        out_features=out_features, in_features=in_features,
        bits=bits, group_size=group_size,
    )
    out_features = _validate_positive_int(out_features, "out_features")
    if start is _UNSET:
        start = 0
    elif isinstance(start, bool) or not isinstance(start, int):
        raise ValueError(f"start must be an integer or None, got {start!r}.")
    if stop is _UNSET:
        stop = out_features
    elif isinstance(stop, bool) or not isinstance(stop, int):
        raise ValueError(f"stop must be an integer or None, got {stop!r}.")
    if start < 0 or stop < start or stop > out_features:
        raise ValueError(
            f"invalid decode row range [{start}, {stop}) for {out_features} rows."
        )
    if start == stop:
        return torch.empty(
            (0, in_features), dtype=dtype, device=packed.device
        )
    _validate_padding(packed[start:stop], in_features, bits)
    return _decode_rows(
        packed[start:stop],
        scales[start:stop],
        offsets[start:stop],
        in_features,
        group_size,
        bits,
        dtype,
        stop - start,
    )


def validate_cdquant_tensors(
    packed: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    *,
    in_features: int,
    group_size,
    bits: int,
    out_features: int | None = None,
) -> None:
    """Validate the persisted ``cdquant-affine-v1`` tensors."""

    if not isinstance(packed, torch.Tensor) or packed.ndim != 2:
        raise ValueError("packed codes must be a two-dimensional torch.Tensor.")
    rows = packed.shape[0]
    if out_features is not None:
        out_features = _validate_positive_int(out_features, "out_features")
        if rows != out_features:
            raise ValueError(
                f"packed codes have {rows} rows, expected {out_features}."
            )
    if rows <= 0:
        raise ValueError("packed codes must have at least one row.")
    _validate_affine_params(
        packed, scales, offsets,
        out_features=rows, in_features=in_features,
        bits=bits, group_size=group_size,
    )
    _validate_padding(packed, in_features, bits)


def decode_cdquant_weight(
    packed: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    *,
    in_features: int,
    group_size,
    bits: int,
    out_features: int | None = None,
    dtype: torch.dtype = torch.float32,
    validate: bool = True,
) -> torch.Tensor:
    """Decode ``scale * code + offset`` in wide precision.

    ``validate=False`` skips the grid and padding checks for callers whose
    immutable packed buffers have already been validated.
    """

    if not isinstance(packed, torch.Tensor) or packed.ndim != 2:
        raise ValueError("packed codes must be a two-dimensional torch.Tensor.")
    rows = packed.shape[0]
    if out_features is not None:
        out_features = _validate_positive_int(out_features, "out_features")
        if rows != out_features:
            raise ValueError(
                f"packed codes have {rows} rows, expected {out_features}."
            )
    if rows <= 0:
        raise ValueError("packed codes must have at least one row.")
    bits = _validate_bits(bits)
    in_features = _validate_positive_int(in_features, "in_features")
    _validate_group_size(group_size)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(
            f"CDQuant decode dtype must be float32 or float64, got {dtype!r}."
        )
    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise ValueError("CDQuant packed codes must be a uint8 torch.Tensor.")
    if packed.ndim != 2 or packed.shape != (
        rows, packed_bytes(in_features, bits)
    ):
        raise ValueError(
            f"packed codes must have shape {(rows, packed_bytes(in_features, bits))}, "
            f"got {tuple(packed.shape)}."
        )
    if validate:
        groups = num_groups(in_features, group_size)
        _validate_scale_offset_tensors(
            scales, offsets, rows, groups, packed.device,
            allowed_dtypes=(torch.float16, torch.float32, torch.float64),
        )
    if validate:
        _validate_padding(packed, in_features, bits)
    return _decode_rows(
        packed,
        scales,
        offsets,
        in_features,
        group_size,
        bits,
        dtype,
        rows,
    )


# Legacy/short aliases retained for the quantizer and module code.
cdquant_group_count = num_groups
cdquant_packed_bytes = packed_bytes
pack_cdquant_codes = pack_codes


def unpack_cdquant_codes(
    packed: torch.Tensor,
    columns: int,
    bits: int,
    *,
    validate_padding: bool = True,
) -> torch.Tensor:
    if not isinstance(packed, torch.Tensor) or packed.ndim != 2:
        raise ValueError("packed codes must be a two-dimensional torch.Tensor.")
    return unpack_codes(
        packed, packed.shape[0], columns, bits, check_padding=validate_padding
    )


def cdquant_payload_bytes(
    in_features: int,
    out_features: int,
    group_size,
    bits: int,
    *,
    parameter_bytes: int = 4,
) -> int:
    return payload_bytes(
        out_features, in_features, group_size, bits,
        parameter_bytes=parameter_bytes,
    )


def cdquant_bpw(
    in_features: int,
    out_features: int,
    group_size,
    bits: int,
    *,
    parameter_bytes: int = 4,
) -> float:
    return stored_bpw(
        out_features, in_features, group_size,
        bits, parameter_bytes=parameter_bytes,
    )


__all__ = [
    "LAYOUT_ID",
    "LAYOUT_VERSION",
    "SUPPORTED_BITS",
    "CDQUANT_LAYOUT_VERSION",
    "CDQUANT_BITS",
    "packed_bytes",
    "num_groups",
    "payload_bytes",
    "stored_bpw",
    "pack_codes",
    "unpack_codes",
    "encode_affine",
    "decode_affine",
    "validate_cdquant_tensors",
    "decode_cdquant_weight",
    "cdquant_group_count",
    "cdquant_packed_bytes",
    "cdquant_payload_bytes",
    "cdquant_bpw",
    "pack_cdquant_codes",
    "unpack_cdquant_codes",
]
