# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed layout for OWQ outlier-aware mixed-precision weights.

The ``owq-v1`` layout stores a per-output-row asymmetric affine grid over all
input columns. Weak columns retain their compensated high-precision values in
a separate payload; their low-bit slots are encoded as the row's zero point so
they decode to zero and are not counted twice.
"""

from __future__ import annotations

import math
from typing import Optional

import torch


LAYOUT_ID = "owq-v1"
LAYOUT_VERSION = 1
SUPPORTED_BITS = (3, 4)
OWQ_BITS = SUPPORTED_BITS
OWQ_LAYOUT_VERSION = LAYOUT_ID

_STORAGE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Bound transient scratch planes without changing the packed layout.  The
# decoded code plane is the API result; scratch stays inside these budgets.
_UNPACK_TILE_ELEMENTS = 1 << 20  # int32 scratch elements (4 MiB)
_RECONSTRUCT_TILE_ELEMENTS = 1 << 20  # FP64 scratch elements (8 MiB)
_QUANTIZE_TILE_ELEMENTS = 1 << 20  # FP64 scratch elements (8 MiB)
_DECODE_TILE_ELEMENTS = 1 << 22  # decoded values per row tile (4M)


def _validate_bits(bits) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(f"OWQ bits must be one of {SUPPORTED_BITS}, got {bits!r}.")
    return bits


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"OWQ {name} must be a positive integer, got {value!r}.")
    return value


def _validate_nonnegative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"OWQ {name} must be a non-negative integer, got {value!r}.")
    return value


def packed_words(in_features: int, bits: int) -> int:
    """Number of int32 words per output row in ``owq-v1``."""

    in_features = _validate_positive_int(in_features, "in_features")
    bits = _validate_bits(bits)
    return math.ceil(in_features / 32) * bits


def packed_bytes(in_features: int, bits: int) -> int:
    return packed_words(in_features, bits) * 4


def _pack_group(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``[rows, 32]`` codes into ``[rows, bits]`` unsigned words."""

    rows = codes.shape[0]
    words = torch.zeros((rows, bits), dtype=torch.int64, device=codes.device)
    for column in range(32):
        value = codes[:, column].to(torch.int64)
        bit_offset = column * bits
        word = bit_offset // 32
        offset = bit_offset % 32
        low_width = min(bits, 32 - offset)
        low_mask = (1 << low_width) - 1
        words[:, word] |= (value & low_mask) << offset
        if low_width < bits:
            remaining = bits - low_width
            high_mask = (1 << remaining) - 1
            words[:, word + 1] |= (value >> low_width) & high_mask
    return words


def _build_unpack_plan(bits: int, device: torch.device):
    """Build the host-decided bit geometry for one packed group width."""

    columns = torch.arange(32, dtype=torch.int32, device=device)
    bit_positions = columns * bits
    word_indices = bit_positions // 32
    offsets = bit_positions % 32
    low_widths = torch.minimum(torch.full_like(offsets, bits), 32 - offsets)
    low_masks = torch.bitwise_left_shift(torch.ones_like(low_widths), low_widths) - 1
    # Whether a field crosses a 32-bit word is a property of ``bits`` alone;
    # decide it on the host instead of synchronizing a device reduction.
    has_crossing = any(((column * bits) % 32) + bits > 32 for column in range(32))
    if has_crossing:
        crossing = low_widths < bits
        high_indices = torch.where(crossing, word_indices + 1, word_indices)
        remaining = torch.where(crossing, bits - low_widths, torch.zeros_like(low_widths))
        high_masks = torch.bitwise_left_shift(torch.ones_like(remaining), remaining) - 1
    else:
        high_indices = None
        high_masks = None
    return (
        word_indices,
        offsets,
        low_widths,
        low_masks,
        has_crossing,
        high_indices,
        high_masks,
    )


def _unpack_groups(words: torch.Tensor, bits: int, plan=None) -> torch.Tensor:
    """Vectorized unpack of ``[rows, groups, bits]`` int32 words.

    The words are signed ``int32`` bit patterns.  Every shift is masked before
    use, so arithmetic right shifts preserve the same low bits as the previous
    unsigned INT64 decode while halving the transient plane width.  Group
    chunks bound live scratch to one pair of int32 planes.
    """

    rows, groups, _ = words.shape
    device = words.device
    out = torch.empty((rows, groups * 32), dtype=torch.uint8, device=device)
    if rows == 0 or groups == 0:
        return out

    if plan is None:
        plan = _build_unpack_plan(bits, device)
    word_indices, offsets, low_widths, low_masks, has_crossing, high_indices, high_masks = plan

    group_tile = max(1, min(groups, _UNPACK_TILE_ELEMENTS // max(1, rows * 32)))
    for start in range(0, groups, group_tile):
        stop = min(start + group_tile, groups)
        part = words[:, start:stop]
        values = part.index_select(2, word_indices)
        values.bitwise_right_shift_(offsets)
        values.bitwise_and_(low_masks)
        if has_crossing:
            high = part.index_select(2, high_indices)
            high.bitwise_and_(high_masks)
            high.bitwise_left_shift_(low_widths)
            values.bitwise_or_(high)
        out[:, start * 32 : stop * 32] = values.to(torch.uint8).reshape(rows, (stop - start) * 32)
    return out


def _words_unsigned(qweight: torch.Tensor) -> torch.Tensor:
    return qweight.to(torch.int64) & 0xFFFFFFFF


def _words_signed(words: torch.Tensor) -> torch.Tensor:
    # Mask before narrowing so every unsigned 32-bit pattern is preserved.
    return (words & 0xFFFFFFFF).to(torch.int32)


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``[rows, columns]`` integer codes into ``int32`` words.

    Each full or partial 32-column group occupies exactly ``bits`` words. Bits
    are little-endian and continuous within a group; unused tail bits are zero.
    """

    bits = _validate_bits(bits)
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
        raise ValueError("OWQ codes must be a two-dimensional tensor.")
    rows, columns = int(codes.shape[0]), int(codes.shape[1])
    if columns <= 0:
        raise ValueError("OWQ codes must have at least one column.")
    if codes.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("OWQ codes must be an integer tensor.")
    limit = 1 << bits
    if bool(((codes < 0) | (codes >= limit)).any()):
        raise ValueError(f"OWQ code out of range for a {bits}-bit grid.")

    groups = math.ceil(columns / 32)
    packed = torch.empty((rows, groups * bits), dtype=torch.int32, device=codes.device)
    group_tile = max(1, min(groups, _UNPACK_TILE_ELEMENTS // max(1, rows * 32)))
    for group_start in range(0, groups, group_tile):
        group_stop = min(group_start + group_tile, groups)
        tile_groups = group_stop - group_start
        tile_columns = tile_groups * 32
        tile = torch.zeros((rows, tile_columns), dtype=torch.int64, device=codes.device)
        column_start = group_start * 32
        column_stop = min(group_stop * 32, columns)
        tile[:, : column_stop - column_start] = codes[:, column_start:column_stop].to(torch.int64)
        grouped = tile.view(rows, tile_groups, 32)
        for offset in range(tile_groups):
            group = group_start + offset
            packed[:, group * bits : (group + 1) * bits] = _words_signed(_pack_group(grouped[:, offset], bits))
    return packed


def _tail_mask(valid_bits: int, total_bits: int, word: int) -> int:
    start = word * 32
    end = start + 32
    invalid_start = max(start, valid_bits)
    invalid_end = min(end, total_bits)
    if invalid_start >= invalid_end:
        return 0
    return ((1 << (invalid_end - invalid_start)) - 1) << (invalid_start - start)


def _validate_padding(qweight: torch.Tensor, in_features: int, bits: int) -> None:
    groups = math.ceil(in_features / 32)
    if groups * bits != int(qweight.shape[1]):
        raise ValueError("OWQ qweight shape does not match the packed word count.")
    remainder = in_features % 32
    if remainder == 0:
        return
    valid_bits = remainder * bits
    total_bits = 32 * bits
    group_words = _words_unsigned(qweight[:, -bits:])
    for word in range(bits):
        mask = _tail_mask(valid_bits, total_bits, word)
        if mask and bool((group_words[:, word] & mask).any()):
            raise ValueError("OWQ packed codes have non-zero padding bits.")


def unpack_codes(
    qweight: torch.Tensor,
    out_features: int,
    in_features: int,
    bits: int,
    *,
    check_padding: bool = True,
) -> torch.Tensor:
    """Unpack ``int32`` words into ``uint8`` codes ``[rows, columns]``."""

    return _unpack_codes(qweight, out_features, in_features, bits, check_padding=check_padding)


def _unpack_codes(
    qweight: torch.Tensor,
    out_features: int,
    in_features: int,
    bits: int,
    *,
    check_padding: bool,
    plan=None,
) -> torch.Tensor:
    bits = _validate_bits(bits)
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    if not isinstance(check_padding, bool):
        raise TypeError("check_padding must be a bool.")
    if not isinstance(qweight, torch.Tensor):
        raise ValueError("OWQ qweight must be a torch.Tensor.")
    if qweight.dtype != torch.int32:
        raise ValueError(f"OWQ qweight must have dtype int32, got {qweight.dtype}.")
    expected = (out_features, packed_words(in_features, bits))
    if qweight.ndim != 2 or tuple(qweight.shape) != expected:
        raise ValueError(f"OWQ qweight must have shape {expected}, got {tuple(qweight.shape)}.")
    if check_padding:
        _validate_padding(qweight, in_features, bits)

    groups = math.ceil(in_features / 32)
    # ``_unpack_groups`` masks every shifted slice, so signed int32 words
    # already carry every bit the previous unsigned INT64 copy did.
    words = qweight.view(out_features, groups, bits)
    return _unpack_groups(words, bits, plan)[:, :in_features]


def pack_zeros(zeros: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack one nibble per row into ``ceil(rows / 2)`` bytes.

    Even rows occupy the low nibble and odd rows the high nibble. A final odd
    row leaves the high nibble zero.
    """

    bits = _validate_bits(bits)
    if not isinstance(zeros, torch.Tensor) or zeros.ndim != 1:
        raise ValueError("OWQ zeros must be a one-dimensional tensor.")
    if zeros.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("OWQ zeros must be an integer tensor.")
    limit = 1 << bits
    if bool(((zeros < 0) | (zeros >= limit)).any()):
        raise ValueError(f"OWQ zero point out of range for {bits} bits.")
    rows = int(zeros.shape[0])
    padded = torch.zeros((rows + 1) // 2 * 2, dtype=torch.int64, device=zeros.device)
    padded[:rows] = zeros.to(torch.int64)
    pairs = padded.view(-1, 2)
    return (pairs[:, 0] | (pairs[:, 1] << 4)).to(torch.uint8)


def unpack_zeros(
    packed: torch.Tensor,
    out_features: int,
    bits: int,
    *,
    check_padding: bool = True,
) -> torch.Tensor:
    bits = _validate_bits(bits)
    out_features = _validate_positive_int(out_features, "out_features")
    if not isinstance(packed, torch.Tensor) or packed.ndim != 1:
        raise ValueError("OWQ packed zeros must be a one-dimensional tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError(f"OWQ packed zeros must have dtype uint8, got {packed.dtype}.")
    expected = (out_features + 1) // 2
    if int(packed.shape[0]) != expected:
        raise ValueError(f"OWQ packed zeros must have shape [{expected}], got {tuple(packed.shape)}.")
    if check_padding and out_features % 2:
        if bool((packed[-1] >> 4).any()):
            raise ValueError("OWQ packed zeros have non-zero tail nibble.")
    zeros = _unpack_zeros_unchecked(packed, out_features)
    if bool((zeros >= (1 << bits)).any()):
        raise ValueError(f"OWQ zero point out of range for {bits} bits.")
    return zeros


def _unpack_zeros_unchecked(packed: torch.Tensor, out_features: int) -> torch.Tensor:
    """Unpack the packed zero nibbles without re-validating the layout."""

    low = (packed & 0x0F).to(torch.int64)
    high = ((packed >> 4) & 0x0F).to(torch.int64)
    return torch.stack((low, high), dim=1).reshape(-1)[:out_features]


def _validate_rows(
    scales: torch.Tensor,
    zeros: torch.Tensor,
    out_features: int,
    bits: int,
    *,
    device: torch.device,
) -> None:
    bits = _validate_bits(bits)
    out_features = _validate_positive_int(out_features, "out_features")
    if not isinstance(scales, torch.Tensor):
        raise ValueError("OWQ scales must be a torch.Tensor.")
    if scales.ndim != 1 or int(scales.shape[0]) != out_features:
        raise ValueError(f"OWQ scales must have shape [{out_features}], got {tuple(scales.shape)}.")
    if scales.dtype not in _STORAGE_DTYPES:
        raise ValueError(f"OWQ scales must use float16, bfloat16, or float32, got {scales.dtype}.")
    if scales.device != device:
        raise ValueError("OWQ scales must be on the same device as qweight.")
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("OWQ scales must be finite.")
    if bool((scales <= 0).any()):
        raise ValueError("OWQ scales must be strictly positive.")
    if not isinstance(zeros, torch.Tensor):
        raise ValueError("OWQ zeros must be a torch.Tensor.")
    if zeros.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("OWQ zeros must be an integer tensor.")
    if zeros.ndim != 1 or int(zeros.shape[0]) != out_features:
        raise ValueError(f"OWQ zeros must have shape [{out_features}], got {tuple(zeros.shape)}.")
    if zeros.device != device:
        raise ValueError("OWQ zeros must be on the same device as qweight.")
    if bool(((zeros < 0) | (zeros >= (1 << bits))).any()):
        raise ValueError(f"OWQ zero point out of range for {bits} bits.")


def quantize_codes(
    weights: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bits: int,
) -> torch.Tensor:
    """Round ``weights`` onto the row-wise asymmetric grid and return codes."""

    bits = _validate_bits(bits)
    if not isinstance(weights, torch.Tensor) or weights.ndim != 2:
        raise ValueError("OWQ weights must be a two-dimensional tensor.")
    rows = int(weights.shape[0])
    columns = int(weights.shape[1])
    _validate_rows(scales, zeros, rows, bits, device=weights.device)
    limit = (1 << bits) - 1
    scale = scales.to(torch.float64)
    zero = zeros.to(torch.float64)
    out = torch.empty((rows, columns), dtype=torch.uint8, device=weights.device)
    if rows == 0 or columns == 0:
        return out
    tile_rows = max(1, _QUANTIZE_TILE_ELEMENTS // max(1, columns))
    with torch.no_grad():
        for start in range(0, rows, tile_rows):
            stop = min(start + tile_rows, rows)
            weights_tile = weights[start:stop]
            if not bool(torch.isfinite(weights_tile).all()):
                raise ValueError("OWQ weights must be finite.")
            codes = torch.round(weights_tile.to(torch.float64) / scale[start:stop].unsqueeze(1)) + zero[
                start:stop
            ].unsqueeze(1)
            codes.clamp_(0, limit)
            out[start:stop] = codes.to(torch.uint8)
    return out


def reconstruct_from_codes(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bits: int,
    *,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Reconstruct weights from integer codes using the stored row grid."""

    bits = _validate_batch_bits(bits)
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
        raise ValueError("OWQ codes must be a two-dimensional tensor.")
    if codes.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("OWQ codes must be an integer tensor.")
    rows = int(codes.shape[0])
    columns = int(codes.shape[1])
    _validate_rows(scales, zeros, rows, bits, device=codes.device)
    out_dtype = torch.float64 if dtype is None else dtype
    out = torch.empty((rows, columns), dtype=out_dtype, device=codes.device)
    if rows == 0 or columns == 0:
        return out
    limit = 1 << bits
    scale = scales.to(torch.float64)
    zero = zeros.to(torch.float64)
    tile_rows = max(1, _RECONSTRUCT_TILE_ELEMENTS // max(1, columns))
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        codes_tile = codes[start:stop]
        if bool(((codes_tile < 0) | (codes_tile >= limit)).any()):
            raise ValueError(f"OWQ code out of range for {bits} bits.")
        out[start:stop] = _reconstruct_tile(
            codes_tile,
            scale[start:stop],
            zero[start:stop],
            out_dtype,
        )
    return out


def _reconstruct_tile(
    codes_tile: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    values = codes_tile.to(torch.float64)
    values.sub_(zero.unsqueeze(1))
    values.mul_(scale.unsqueeze(1))
    return values.to(dtype=out_dtype)


def _reconstruct_codes_unchecked(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    out_dtype = torch.float64 if dtype is None else dtype
    rows, columns = int(codes.shape[0]), int(codes.shape[1])
    out = torch.empty((rows, columns), dtype=out_dtype, device=codes.device)
    if rows == 0 or columns == 0:
        return out
    scale = scales.to(torch.float64)
    zero = zeros.to(torch.float64)
    tile_rows = max(1, _RECONSTRUCT_TILE_ELEMENTS // max(1, columns))
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        out[start:stop] = _reconstruct_tile(
            codes[start:stop],
            scale[start:stop],
            zero[start:stop],
            out_dtype,
        )
    return out


def _validate_batch_bits(bits) -> int:
    return _validate_bits(bits)


def validate_owq_tensors(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    weak_indices: torch.Tensor,
    weak_weight: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    bits: int,
    check_zero_slots: bool = True,
) -> None:
    """Validate every persistent tensor of the ``owq-v1`` layout."""

    bits = _validate_batch_bits(bits)
    in_features = _validate_positive_int(in_features, "in_features")
    out_features = _validate_positive_int(out_features, "out_features")
    if not isinstance(qweight, torch.Tensor) or qweight.ndim != 2:
        raise ValueError("OWQ qweight must be a two-dimensional tensor.")
    if qweight.dtype != torch.int32:
        raise ValueError(f"OWQ qweight must have dtype int32, got {qweight.dtype}.")
    expected_qshape = (out_features, packed_words(in_features, bits))
    if tuple(qweight.shape) != expected_qshape:
        raise ValueError(f"OWQ qweight must have shape {expected_qshape}, got {tuple(qweight.shape)}.")
    _validate_padding(qweight, in_features, bits)
    if not isinstance(scales, torch.Tensor) or scales.ndim != 1:
        raise ValueError("OWQ scales must be a one-dimensional tensor.")
    if int(scales.shape[0]) != out_features:
        raise ValueError(f"OWQ scales must have shape [{out_features}], got {tuple(scales.shape)}.")
    if scales.dtype not in _STORAGE_DTYPES:
        raise ValueError(f"OWQ scales must use float16, bfloat16, or float32, got {scales.dtype}.")
    if qweight.device != scales.device:
        raise ValueError("OWQ scales must be on the same device as qweight.")
    if not isinstance(zeros, torch.Tensor) or zeros.dtype != torch.uint8:
        raise ValueError("OWQ packed zeros must have dtype uint8.")
    expected_zshape = ((out_features + 1) // 2,)
    if zeros.ndim != 1 or tuple(zeros.shape) != expected_zshape:
        raise ValueError(f"OWQ packed zeros must have shape {expected_zshape}, got {tuple(zeros.shape)}.")
    if zeros.device != qweight.device:
        raise ValueError("OWQ packed zeros must be on the same device as qweight.")
    unpacked_zeros = unpack_zeros(zeros, out_features, bits)
    _validate_rows(scales, unpacked_zeros, out_features, bits, device=qweight.device)
    if not isinstance(weak_indices, torch.Tensor) or weak_indices.ndim != 1:
        raise ValueError("OWQ weak_indices must be a one-dimensional tensor.")
    if weak_indices.dtype != torch.int32:
        raise ValueError("OWQ weak_indices must have dtype int32.")
    if weak_indices.device != qweight.device:
        raise ValueError("OWQ weak_indices must be on the same device as qweight.")
    weak_count = int(weak_indices.shape[0])
    if weak_count > in_features:
        raise ValueError("OWQ weak_columns cannot exceed in_features.")
    if weak_count:
        if bool((weak_indices < 0).any()) or bool((weak_indices >= in_features).any()):
            raise ValueError("OWQ weak_indices are out of range.")
        if weak_count > 1 and bool((weak_indices[1:] <= weak_indices[:-1]).any()):
            raise ValueError("OWQ weak_indices must be strictly ascending.")
    if not isinstance(weak_weight, torch.Tensor) or weak_weight.ndim != 2:
        raise ValueError("OWQ weak_weight must be a two-dimensional tensor.")
    expected_wwshape = (out_features, weak_count)
    if tuple(weak_weight.shape) != expected_wwshape:
        raise ValueError(f"OWQ weak_weight must have shape {expected_wwshape}, got {tuple(weak_weight.shape)}.")
    if weak_weight.device != qweight.device:
        raise ValueError("OWQ weak_weight must be on the same device as qweight.")
    if weak_weight.dtype != scales.dtype:
        raise ValueError("OWQ weak_weight must use the same dtype as scales.")
    if not bool(torch.isfinite(weak_weight).all()):
        raise ValueError("OWQ weak_weight must be finite.")
    check_weak_slots = check_zero_slots and weak_count > 0
    max_code = (1 << bits) - 1
    endpoint = torch.maximum(unpacked_zeros, max_code - unpacked_zeros)
    check_decode_range = not bool(torch.isfinite(scales.float() * endpoint).all())
    if not (check_weak_slots or check_decode_range):
        return

    # Validate actual stored codes. A finite scale may overflow only at
    # unused endpoints, and validation must not unpack the full projection.
    columns = weak_indices.long()
    rows_per_tile = max(1, (1 << 20) // in_features)
    for start in range(0, out_features, rows_per_tile):
        stop = min(start + rows_per_tile, out_features)
        codes = unpack_codes(qweight[start:stop], stop - start, in_features, bits, check_padding=False)
        zero_points = unpacked_zeros[start:stop].unsqueeze(1)
        if check_weak_slots:
            slots = codes.index_select(1, columns)
            if not torch.equal(slots, zero_points.expand_as(slots)):
                raise ValueError("OWQ weak-column low-bit slots must hold the row zero point.")
        if check_decode_range:
            extent = torch.maximum(
                codes.amax(dim=1) - zero_points.flatten(),
                zero_points.flatten() - codes.amin(dim=1),
            )
            if not bool(torch.isfinite(scales[start:stop].float() * extent).all()):
                raise ValueError("OWQ packed codes overflow FP32 decode.")


def _validate_row_bounds(start: int, stop: int, out_features: int) -> None:
    if not isinstance(start, int) or not isinstance(stop, int):
        raise ValueError("OWQ row bounds must be integers.")
    if start < 0 or stop < start or stop > out_features:
        raise ValueError("OWQ row bounds are out of range.")
    _validate_positive_int(stop - start, "out_features")


def _decode_rows_validated(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zero_points: torch.Tensor,
    *,
    start: int,
    stop: int,
    in_features: int,
    bits: int,
    dtype: torch.dtype,
    plan=None,
) -> torch.Tensor:
    """Decode rows after validating the layout and row parameters."""

    rows = stop - start
    out = torch.empty((rows, in_features), dtype=dtype, device=qweight.device)
    if plan is None:
        plan = _build_unpack_plan(bits, qweight.device)
    tile_rows = max(1, _DECODE_TILE_ELEMENTS // max(1, in_features))
    for row_start in range(0, rows, tile_rows):
        row_stop = min(row_start + tile_rows, rows)
        codes = _unpack_codes(
            qweight[start + row_start : start + row_stop],
            out_features=row_stop - row_start,
            in_features=in_features,
            bits=bits,
            check_padding=False,
            plan=plan,
        )
        out[row_start:row_stop] = _reconstruct_codes_unchecked(
            codes,
            scales[start + row_start : start + row_stop],
            zero_points[start + row_start : start + row_stop],
            dtype=dtype,
        )
    return out


def decode_owq_rows(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    start: int,
    stop: int,
    in_features: int,
    out_features: int,
    bits: int,
    dtype: torch.dtype = torch.float32,
    validate: bool = False,
) -> torch.Tensor:
    """Decode rows, optionally checking padding and scales outside the selection."""

    bits = _validate_batch_bits(bits)
    in_features = _validate_positive_int(in_features, "in_features")
    out_features = _validate_positive_int(out_features, "out_features")
    if validate:
        if not isinstance(qweight, torch.Tensor) or qweight.dtype != torch.int32:
            raise ValueError("OWQ qweight must be an int32 tensor.")
        expected = (out_features, packed_words(in_features, bits))
        if tuple(qweight.shape) != expected:
            raise ValueError(f"OWQ qweight must have shape {expected}, got {tuple(qweight.shape)}.")
        _validate_padding(qweight, in_features, bits)
    _validate_row_bounds(start, stop, out_features)
    zero_points = unpack_zeros(zeros, out_features, bits)
    if validate:
        _validate_rows(scales, zero_points, out_features, bits, device=qweight.device)
    else:
        _validate_rows(scales[start:stop], zero_points[start:stop], stop - start, bits, device=qweight.device)
    return _decode_rows_validated(
        qweight,
        scales,
        zero_points,
        start=start,
        stop=stop,
        in_features=in_features,
        bits=bits,
        dtype=dtype,
    )


def decode_owq_weight(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    weak_indices: Optional[torch.Tensor] = None,
    weak_weight: Optional[torch.Tensor] = None,
    *,
    in_features: int,
    out_features: int,
    bits: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    bits = _validate_batch_bits(bits)
    if weak_indices is not None or weak_weight is not None:
        if weak_indices is None or weak_weight is None:
            raise ValueError("OWQ weak_indices and weak_weight must be supplied together.")
        validate_owq_tensors(
            qweight,
            scales,
            zeros,
            weak_indices,
            weak_weight,
            in_features=in_features,
            out_features=out_features,
            bits=bits,
        )
    else:
        if not isinstance(qweight, torch.Tensor) or qweight.dtype != torch.int32:
            raise ValueError("OWQ qweight must be an int32 tensor.")
        if not isinstance(scales, torch.Tensor) or not isinstance(zeros, torch.Tensor):
            raise ValueError("OWQ scales and zeros must be tensors.")
        if tuple(qweight.shape) != (out_features, packed_words(in_features, bits)):
            raise ValueError("OWQ qweight has an invalid shape.")
        if qweight.device != scales.device or qweight.device != zeros.device:
            raise ValueError("OWQ tensors must be on the same device.")
        _validate_padding(qweight, in_features, bits)
        _validate_rows(
            scales,
            unpack_zeros(zeros, out_features, bits),
            out_features,
            bits,
            device=qweight.device,
        )
    decoded = _decode_rows_validated(
        qweight,
        scales,
        _unpack_zeros_unchecked(zeros, out_features),
        start=0,
        stop=out_features,
        in_features=in_features,
        bits=bits,
        dtype=dtype,
    )
    if weak_indices is not None:
        decoded[:, weak_indices.to(torch.long)] = weak_weight.to(torch.float64).to(dtype)
    return decoded


def payload_bytes(
    out_features: int,
    in_features: int,
    bits: int = 3,
    weak_columns: int = 0,
    storage_bytes: int = 2,
    *,
    bias_bytes: int = 0,
) -> int:
    """Physical payload bytes of one ``owq-v1`` projection."""

    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    bits = _validate_batch_bits(bits)
    weak_columns = _validate_nonnegative_int(weak_columns, "weak_columns")
    if weak_columns > in_features:
        raise ValueError("OWQ weak_columns cannot exceed in_features.")
    if storage_bytes not in (2, 4):
        raise ValueError("OWQ storage_bytes must be 2 or 4.")
    bias_bytes = _validate_nonnegative_int(bias_bytes, "bias_bytes")
    return (
        out_features * packed_bytes(in_features, bits)
        + out_features * storage_bytes
        + math.ceil(out_features / 2)
        + weak_columns * out_features * storage_bytes
        + weak_columns * 4
        + bias_bytes
    )


def stored_bpw(
    out_features: int,
    in_features: int,
    bits: int = 3,
    weak_columns: int = 0,
    storage_bytes: int = 2,
    *,
    bias_bytes: int = 0,
) -> float:
    """Stored bits per weight for one ``owq-v1`` projection."""

    payload = payload_bytes(
        out_features,
        in_features,
        bits,
        weak_columns,
        storage_bytes,
        bias_bytes=bias_bytes,
    )
    return 8.0 * payload / (out_features * in_features)


__all__ = [
    "LAYOUT_ID",
    "LAYOUT_VERSION",
    "SUPPORTED_BITS",
    "OWQ_BITS",
    "OWQ_LAYOUT_VERSION",
    "packed_words",
    "packed_bytes",
    "pack_codes",
    "unpack_codes",
    "pack_zeros",
    "unpack_zeros",
    "quantize_codes",
    "reconstruct_from_codes",
    "validate_owq_tensors",
    "decode_owq_rows",
    "decode_owq_weight",
    "payload_bytes",
    "stored_bpw",
]
