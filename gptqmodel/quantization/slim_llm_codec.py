# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed variable-width layout for SliM-LLM weight-only quantization.

The ``slim-llm-v1`` layout stores one base-width choice per input group and
per-row affine parameters.  Codes are packed group by group, low bit first,
with each group byte-aligned.  A one-bit group uses the stored scale as the
half-distance and the stored zero as the group mean, so its two code values
decode to ``zero - scale`` and ``zero + scale``.  Groups of two or more bits
use the ordinary affine form ``scale * (code - zero)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


SLIM_LLM_LAYOUT_VERSION = "slim-llm-v1"
SLIM_LLM_SUPPORTED_BITS = (2, 3, 4)

__all__ = [
    "SLIM_LLM_LAYOUT_VERSION",
    "SLIM_LLM_SUPPORTED_BITS",
    "decode_slim_llm_rows",
    "decode_slim_llm_weight",
    "group_byte_lengths",
    "pack_codes",
    "pack_grouped_codes",
    "row_byte_length",
    "slim_llm_group_lengths",
    "slim_llm_payload_bytes",
    "slim_llm_stored_bpw",
    "unpack_codes",
    "unpack_grouped_codes",
    "validate_slim_llm_tensors",
]


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"SliM-LLM {name} must be a positive integer, got {value!r}.")
    return int(value)


def _nonnegative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"SliM-LLM {name} must be a non-negative integer, got {value!r}.")
    return int(value)


def slim_llm_group_lengths(in_features: int, group_size: int) -> tuple[int, ...]:
    """Return the input-column count of each contiguous group."""

    in_features = _positive_int(in_features, "in_features")
    group_size = _positive_int(group_size, "group_size")
    full, remainder = divmod(in_features, group_size)
    lengths = [group_size] * full
    if remainder:
        lengths.append(remainder)
    return tuple(lengths)


def _check_group_bits(group_bits, groups: int) -> list[int]:
    if not isinstance(group_bits, torch.Tensor):
        raise TypeError("SliM-LLM group_bits must be a torch.Tensor.")
    if group_bits.ndim != 1 or group_bits.shape[0] != groups:
        raise ValueError(
            f"SliM-LLM group_bits must have shape ({groups},), got {tuple(group_bits.shape)}."
        )
    if group_bits.dtype != torch.uint8:
        raise ValueError(f"SliM-LLM group_bits must be uint8, got {group_bits.dtype}.")
    widths = [int(value) for value in group_bits.tolist()]
    if any(width <= 0 or width > 8 for width in widths):
        raise ValueError("SliM-LLM group bit widths must be between 1 and 8.")
    return widths


def group_byte_lengths(lengths: Sequence[int], group_bits: Sequence[int]) -> tuple[int, ...]:
    if len(lengths) != len(group_bits):
        raise ValueError("SliM-LLM group lengths and bit widths must have equal lengths.")
    return tuple((int(length) * int(bits) + 7) // 8 for length, bits in zip(lengths, group_bits))


def row_byte_length(in_features: int, group_size: int, group_bits: Sequence[int]) -> int:
    lengths = slim_llm_group_lengths(in_features, group_size)
    if len(lengths) != len(group_bits):
        raise ValueError(
            f"SliM-LLM expected {len(lengths)} group bit widths, got {len(group_bits)}."
        )
    return sum(group_byte_lengths(lengths, group_bits))


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``[rows, columns]`` integer codes low-bit-first into uint8 bytes."""

    bits = _positive_int(bits, "bits")
    if bits > 8:
        raise ValueError(f"SliM-LLM bit width must not exceed 8, got {bits}.")
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
        raise ValueError("SliM-LLM codes must be a two-dimensional tensor.")
    if codes.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError(f"SliM-LLM codes must have an integer dtype, got {codes.dtype}.")
    rows, columns = int(codes.shape[0]), int(codes.shape[1])
    limit = 1 << bits
    if codes.numel():
        minimum, maximum = torch.aminmax(codes)
        # The exclusive limit can overflow the input dtype (e.g. 256 for uint8).
        if bool((minimum < 0) | (maximum.long() >= limit)):
            raise ValueError(
                f"SliM-LLM codes must be in [0, {limit - 1}], got min={int(minimum)} max={int(maximum)}."
            )
    nbytes = (columns * bits + 7) // 8
    if rows == 0 or columns == 0:
        return torch.zeros((rows, nbytes), dtype=torch.uint8, device=codes.device)
    out = torch.empty((rows, nbytes), dtype=torch.uint8, device=codes.device)
    positions = torch.arange(columns, device=codes.device, dtype=torch.int64) * bits
    # Bound the code and bit-plane scratch to a fixed element budget.  The
    # packed result itself is still one full-size uint8 payload.
    rows_per_chunk = max(1, (1 << 21) // max(1, columns))
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        work = torch.zeros((stop - start, nbytes), dtype=torch.uint8, device=codes.device)
        code8 = codes[start:stop].to(torch.uint8)
        for bit in range(bits):
            offsets = positions + bit
            byte_index = offsets // 8
            mask = (1 << (offsets % 8)).to(torch.uint8)
            plane = code8 >> bit
            plane.bitwise_and_(1)
            plane.mul_(mask)
            work.index_add_(1, byte_index, plane)
        out[start:stop] = work
    return out


def unpack_codes(packed: torch.Tensor, columns: int, bits: int) -> torch.Tensor:
    """Unpack low-bit-first uint8 bytes into ``[rows, columns]`` int64 codes."""

    bits = _positive_int(bits, "bits")
    columns = _nonnegative_int(columns, "columns")
    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise ValueError("SliM-LLM packed codes must be a uint8 tensor.")
    if packed.ndim != 2:
        raise ValueError(
            f"SliM-LLM packed codes must be two-dimensional, got {tuple(packed.shape)}."
        )
    rows = int(packed.shape[0])
    expected = (columns * bits + 7) // 8
    if int(packed.shape[1]) != expected:
        raise ValueError(
            f"SliM-LLM packed codes must have shape ({rows}, {expected}), "
            f"got {tuple(packed.shape)}."
        )
    if rows == 0 or columns == 0:
        return torch.empty((rows, columns), dtype=torch.int64, device=packed.device)
    positions = torch.arange(columns, device=packed.device, dtype=torch.int64) * bits
    result = torch.zeros((rows, columns), dtype=torch.int64, device=packed.device)
    for bit in range(bits):
        offsets = positions + bit
        byte_index = offsets // 8
        shift = offsets % 8
        plane = (packed[:, byte_index] >> shift) & 1
        result |= plane.to(torch.int64) << bit
    return result


def pack_grouped_codes(groups: Sequence[torch.Tensor], group_bits: Sequence[int]) -> torch.Tensor:
    """Pack group tensors ``[rows, group_len]`` into one flat uint8 payload."""

    if not groups:
        raise ValueError("SliM-LLM requires at least one code group.")
    rows = int(groups[0].shape[0])
    if any(group.ndim != 2 or int(group.shape[0]) != rows for group in groups):
        raise ValueError("SliM-LLM code groups must be 2-D tensors with the same row count.")
    if len(groups) != len(group_bits):
        raise ValueError("SliM-LLM code groups and bit widths must have equal lengths.")
    packed_groups = [pack_codes(group, int(bits)) for group, bits in zip(groups, group_bits)]
    widths = [int(packed.shape[1]) for packed in packed_groups]
    row_bytes = sum(widths)
    device = groups[0].device
    out = torch.zeros((rows, row_bytes), dtype=torch.uint8, device=device)
    cursor = 0
    for packed, width in zip(packed_groups, widths):
        out[:, cursor : cursor + width] = packed.to(device=device)
        cursor += width
    return out.reshape(-1).contiguous()


def unpack_grouped_codes(
    packed: torch.Tensor,
    rows: int,
    lengths: Sequence[int],
    group_bits: Sequence[int],
) -> list[torch.Tensor]:
    """Unpack a flat uint8 payload into per-group ``[rows, length]`` codes."""

    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise ValueError("SliM-LLM packed codes must be a uint8 tensor.")
    if packed.ndim != 1:
        raise ValueError("SliM-LLM packed codes must be one-dimensional.")
    rows = _nonnegative_int(rows, "rows")
    widths = [int(bits) for bits in group_bits]
    byte_lengths = group_byte_lengths(lengths, widths)
    row_bytes = sum(byte_lengths)
    if packed.numel() != rows * row_bytes:
        raise ValueError(
            f"SliM-LLM packed codes have {packed.numel()} bytes, expected {rows * row_bytes}."
        )
    if rows == 0:
        return [torch.empty((0, int(length)), dtype=torch.int64, device=packed.device)
                for length in lengths]
    view = packed.reshape(rows, row_bytes)
    groups = []
    cursor = 0
    for length, bits, width in zip(lengths, widths, byte_lengths):
        groups.append(unpack_codes(view[:, cursor : cursor + width], int(length), int(bits)))
        cursor += width
    return groups


def _check_metadata_tensors(
    codes: torch.Tensor,
    group_bits: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_size: int,
    base_bits: int | None,
) -> _SlimLLMLayout:
    out_features = _positive_int(out_features, "out_features")
    in_features = _positive_int(in_features, "in_features")
    lengths = slim_llm_group_lengths(in_features, group_size)
    groups = len(lengths)
    widths = _check_group_bits(group_bits, groups)
    if base_bits is not None:
        allowed = {base_bits - 1, base_bits, base_bits + 1}
        if any(width not in allowed for width in widths):
            raise ValueError(
                f"SliM-LLM group bit widths must be in {sorted(allowed)}, got {widths}."
            )
    if not isinstance(codes, torch.Tensor) or codes.dtype != torch.uint8 or codes.ndim != 1:
        raise ValueError("SliM-LLM codes must be a one-dimensional uint8 tensor.")
    byte_lengths = group_byte_lengths(lengths, widths)
    row_bytes = sum(byte_lengths)
    expected_bytes = out_features * row_bytes
    if codes.numel() != expected_bytes:
        raise ValueError(
            f"SliM-LLM codes must have {expected_bytes} bytes, got {codes.numel()}."
        )
    for name, tensor in (("scales", scales), ("zeros", zeros)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"SliM-LLM {name} must be a tensor.")
        if tensor.dtype != torch.float16:
            raise ValueError(f"SliM-LLM {name} must be float16, got {tensor.dtype}.")
        if tuple(tensor.shape) != (out_features, groups):
            raise ValueError(
                f"SliM-LLM {name} must have shape {(out_features, groups)}, got {tuple(tensor.shape)}."
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"SliM-LLM {name} must contain finite values.")
    for group_index, width in enumerate(widths):
        scale = scales[:, group_index]
        if width == 1:
            if bool((scale < 0).any()):
                raise ValueError("SliM-1-bit scales must be non-negative.")
        elif bool((scale <= 0).any()):
            raise ValueError("SliM-2+-bit scales must be positive.")
    return _SlimLLMLayout(
        lengths=lengths,
        widths=tuple(widths),
        byte_lengths=byte_lengths,
        row_bytes=row_bytes,
    )


def _validate_padding(
    codes: torch.Tensor,
    out_features: int,
    layout: _SlimLLMLayout,
) -> None:
    if layout.row_bytes == 0:
        return
    view = codes.reshape(out_features, layout.row_bytes)
    cursor = 0
    for length, bits, byte_length in zip(layout.lengths, layout.widths, layout.byte_lengths):
        remainder = (length * bits) % 8
        if remainder:
            mask = (0xFF << remainder) & 0xFF
            if bool((view[:, cursor + byte_length - 1].to(torch.int32) & mask).any()):
                raise ValueError("SliM-LLM group has non-zero padding bits.")
        cursor += byte_length


def _validate_slim_llm_tensors_layout(
    codes: torch.Tensor,
    group_bits: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_size: int,
    base_bits: int | None = None,
) -> _SlimLLMLayout:
    layout = _check_metadata_tensors(
        codes,
        group_bits,
        scales,
        zeros,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        base_bits=base_bits,
    )
    _validate_padding(codes, int(out_features), layout)
    return layout


def validate_slim_llm_tensors(
    codes: torch.Tensor,
    group_bits: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_size: int,
    base_bits: int | None = None,
) -> None:
    """Validate every persisted SliM-LLM payload tensor before use."""

    _validate_slim_llm_tensors_layout(
        codes,
        group_bits,
        scales,
        zeros,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        base_bits=base_bits,
    )


@dataclass(frozen=True, slots=True)
class _SlimLLMLayout:
    lengths: tuple[int, ...]
    widths: tuple[int, ...]
    byte_lengths: tuple[int, ...]
    row_bytes: int


def _build_slim_llm_layout(
    in_features: int,
    group_size: int,
    group_bits: torch.Tensor,
) -> _SlimLLMLayout:
    lengths = slim_llm_group_lengths(in_features, group_size)
    widths = tuple(int(value) for value in group_bits.tolist())
    byte_lengths = group_byte_lengths(lengths, widths)
    return _SlimLLMLayout(
        lengths=lengths,
        widths=widths,
        byte_lengths=byte_lengths,
        row_bytes=sum(byte_lengths),
    )


def _decode_slim_llm_rows_with_layout(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    layout: _SlimLLMLayout,
    row_start: int = 0,
    row_stop: int | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    out_features = _positive_int(out_features, "out_features")
    in_features = _positive_int(in_features, "in_features")
    if row_stop is None:
        row_stop = out_features
    if row_start < 0 or row_stop > out_features or row_start > row_stop:
        raise ValueError(
            f"SliM-LLM row range [{row_start}, {row_stop}) is outside [0, {out_features}]."
        )
    device = codes.device
    tile_rows = row_stop - row_start
    if tile_rows == 0:
        return torch.empty((0, in_features), dtype=dtype, device=device)
    packed_rows = codes.reshape(out_features, layout.row_bytes)[row_start:row_stop]
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    out = torch.empty((tile_rows, in_features), dtype=dtype, device=device)
    cursor = 0
    column = 0
    for group_index, (length, bits, byte_length) in enumerate(
        zip(layout.lengths, layout.widths, layout.byte_lengths)
    ):
        packed_group = packed_rows[:, cursor : cursor + byte_length]
        q_codes = unpack_codes(packed_group, length, bits).to(work_dtype)
        scale = scales[row_start:row_stop, group_index].to(work_dtype).unsqueeze(1)
        zero = zeros[row_start:row_stop, group_index].to(work_dtype).unsqueeze(1)
        if bits == 1:
            decoded = zero + (2.0 * q_codes - 1.0) * scale
        else:
            decoded = scale * (q_codes - zero)
        out[:, column : column + length] = decoded
        cursor += byte_length
        column += length
    return out.to(dtype)


def decode_slim_llm_rows(
    codes: torch.Tensor,
    group_bits: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_size: int,
    row_start: int = 0,
    row_stop: int | None = None,
    dtype: torch.dtype = torch.float64,
    validate: bool = True,
) -> torch.Tensor:
    """Decode a bounded output-row slice ``[row_start:row_stop]``."""

    out_features = _positive_int(out_features, "out_features")
    in_features = _positive_int(in_features, "in_features")
    if row_stop is None:
        row_stop = out_features
    if row_start < 0 or row_stop > out_features or row_start > row_stop:
        raise ValueError(
            f"SliM-LLM row range [{row_start}, {row_stop}) is outside [0, {out_features}]."
        )
    layout: _SlimLLMLayout | None = None
    if validate:
        layout = _validate_slim_llm_tensors_layout(
            codes,
            group_bits,
            scales,
            zeros,
            out_features=out_features,
            in_features=in_features,
            group_size=group_size,
        )
    if row_stop == row_start:
        return torch.empty((0, in_features), dtype=dtype, device=codes.device)
    if layout is None:
        layout = _build_slim_llm_layout(in_features, group_size, group_bits)
    return _decode_slim_llm_rows_with_layout(
        codes,
        scales,
        zeros,
        out_features=out_features,
        in_features=in_features,
        layout=layout,
        row_start=row_start,
        row_stop=row_stop,
        dtype=dtype,
    )


def decode_slim_llm_weight(
    codes: torch.Tensor,
    group_bits: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_size: int,
    dtype: torch.dtype = torch.float64,
    validate: bool = True,
) -> torch.Tensor:
    """Decode the full ``[out_features, in_features]`` weight."""

    return decode_slim_llm_rows(
        codes,
        group_bits,
        scales,
        zeros,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        row_start=0,
        row_stop=out_features,
        dtype=dtype,
        validate=validate,
    )


def slim_llm_payload_bytes(
    out_features: int,
    in_features: int,
    group_size: int,
    group_bits: torch.Tensor | Sequence[int],
) -> int:
    """Physical bytes of one SliM-LLM projection, excluding bias and headers."""

    out_features = _positive_int(out_features, "out_features")
    in_features = _positive_int(in_features, "in_features")
    lengths = slim_llm_group_lengths(in_features, group_size)
    if isinstance(group_bits, torch.Tensor):
        widths = [int(value) for value in group_bits.tolist()]
    else:
        widths = [int(value) for value in group_bits]
    if len(widths) != len(lengths):
        raise ValueError("SliM-LLM group bit widths do not match the group count.")
    code_bytes = out_features * sum(group_byte_lengths(lengths, widths))
    parameter_bytes = out_features * len(lengths) * 2 * 2
    bit_width_bytes = len(lengths)
    return code_bytes + parameter_bytes + bit_width_bytes


def slim_llm_stored_bpw(
    out_features: int,
    in_features: int,
    group_size: int,
    group_bits: torch.Tensor | Sequence[int],
) -> float:
    payload = slim_llm_payload_bytes(out_features, in_features, group_size, group_bits)
    return 8.0 * payload / (int(out_features) * int(in_features))
