# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded-scratch repacking and validation for packed GPTQ/AWQ weights.

The historical helpers unpack a full ``[K, N]`` int32 code matrix, validate
it, and repack it.  For a 4096x4096 4-bit layer that temporary is 64 MiB even
though the packed payload is 8 MiB, and the AWQ path also widened it to
int64.  These helpers decode and validate in bounded tiles so post-init peak
memory scales with the packed weight plus one small tile.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from .marlin_scalar_type import ScalarType


_PACK_TILE_BYTES = 4 * 1024 * 1024


def _pack_factor(qtype: ScalarType) -> int:
    bits = qtype.size_bits
    if bits <= 0 or 32 % bits != 0:
        raise ValueError(f"Unsupported packed bit width: {bits}")
    return 32 // bits


def _tile_rows(columns: int, tile_bytes: int) -> int:
    """Return a row count whose int32 tile fits in ``tile_bytes``."""
    if columns <= 0:
        raise ValueError(f"columns must be positive, got {columns}")
    if tile_bytes <= 0:
        raise ValueError(f"tile_bytes must be positive, got {tile_bytes}")
    bytes_per_row = columns * torch.int32.itemsize
    return max(1, tile_bytes // bytes_per_row)


def _decode_gptq_rows(
    packed: torch.Tensor,
    bits: int,
    row_start: int,
    row_stop: int,
) -> torch.Tensor:
    """Decode GPTQ-packed rows ``[row_start, row_stop)`` into int32 codes."""
    pack_factor = 32 // bits
    mask = (1 << bits) - 1
    word_start = row_start // pack_factor
    word_stop = (row_stop + pack_factor - 1) // pack_factor
    words = packed[word_start:word_stop]
    decoded = torch.empty(
        (word_stop - word_start) * pack_factor,
        packed.shape[1],
        dtype=torch.int32,
        device=packed.device,
    )
    for lane in range(pack_factor):
        values = decoded[lane::pack_factor]
        torch.bitwise_right_shift(words, lane * bits, out=values)
        values.bitwise_and_(mask)
    offset = row_start - word_start * pack_factor
    return decoded[offset : offset + (row_stop - row_start)]


def permute_gptq_packed_rows(
    qweight: torch.Tensor,
    qtype: ScalarType,
    perm: torch.Tensor,
    *,
    tile_bytes: int = _PACK_TILE_BYTES,
    column_major: bool = False,
) -> torch.Tensor:
    """Reorder GPTQ-packed rows by ``perm`` without unpacking the matrix.

    ``qweight`` is the packed ``[K / pack_factor, N]`` int32 tensor and
    ``perm`` maps each logical output row to its source row.  The result keeps
    the same GPTQ packing; ``column_major=True`` returns the ``[K / pack_factor,
    N]`` view whose storage is contiguous along the packed K axis, ready for
    Machete prepack without a second full-plane transpose copy.
    """
    if qweight.ndim != 2:
        raise ValueError(f"qweight must be 2-D, got shape {tuple(qweight.shape)}")
    if qweight.dtype != torch.int32:
        raise ValueError(f"qweight must be int32, got {qweight.dtype}")
    bits = qtype.size_bits
    pack_factor = _pack_factor(qtype)
    word_rows, columns = qweight.shape
    rows = word_rows * pack_factor
    if perm.numel() != rows:
        raise ValueError(f"perm must have {rows} entries (K={rows}), got {perm.numel()}")

    perm_i64 = perm.to(device=qweight.device, dtype=torch.int64)
    src_words = (perm_i64 // pack_factor).view(word_rows, pack_factor)
    src_nibbles = (perm_i64 % pack_factor).to(torch.int32).view(word_rows, pack_factor)
    mask = (1 << bits) - 1

    if column_major:
        out = torch.empty(
            (columns, word_rows), dtype=torch.int32, device=qweight.device
        ).t()
    else:
        out = torch.empty((word_rows, columns), dtype=torch.int32, device=qweight.device)
    chunk_words = max(1, _tile_rows(columns, tile_bytes))
    for start in range(0, word_rows, chunk_words):
        stop = min(start + chunk_words, word_rows)
        # Accumulate directly in the output and keep only one gathered lane live.
        chunk = out[start:stop]
        for lane in range(pack_factor):
            source_word = src_words[start:stop, lane]
            source_nibble = src_nibbles[start:stop, lane] * bits
            gathered = qweight[source_word]
            gathered.bitwise_right_shift_(source_nibble.unsqueeze(1))
            gathered.bitwise_and_(mask)
            if lane == 0:
                chunk.copy_(gathered)
            else:
                gathered.bitwise_left_shift_(lane * bits)
                chunk.bitwise_or_(gathered)
            del gathered
    return out


def repack_awq_packed_to_gptq(
    qweight: torch.Tensor,
    qtype: ScalarType,
    undo_interleave: Sequence[int],
    *,
    tile_bytes: int = _PACK_TILE_BYTES,
    column_major: bool = False,
) -> torch.Tensor:
    """Convert AWQ N-packed weights to contiguous GPTQ K-packed weights.

    ``undo_interleave[j]`` names the packed nibble that becomes logical column
    ``j`` within a word.  The conversion is tiled over output K words so no
    full ``[K, N]`` int32 or int64 code matrix is materialised.
    """
    if qweight.ndim != 2:
        raise ValueError(f"qweight must be 2-D, got shape {tuple(qweight.shape)}")
    if qweight.dtype != torch.int32:
        raise ValueError(f"qweight must be int32, got {qweight.dtype}")
    bits = qtype.size_bits
    pack_factor = _pack_factor(qtype)
    order = tuple(int(value) for value in undo_interleave)
    if sorted(order) != list(range(pack_factor)):
        raise ValueError(f"undo_interleave must permute 0..{pack_factor - 1}, got {order}")
    rows, packed_columns = qweight.shape
    if rows % pack_factor != 0:
        raise ValueError(f"qweight rows ({rows}) must be divisible by pack_factor {pack_factor}")

    word_rows = rows // pack_factor
    columns = packed_columns * pack_factor
    mask = (1 << bits) - 1
    word_chunk = max(
        1,
        _tile_rows(columns, tile_bytes) // pack_factor,
    )
    if column_major:
        out = torch.empty(
            (columns, word_rows), dtype=torch.int32, device=qweight.device
        ).t()
    else:
        out = torch.empty((word_rows, columns), dtype=torch.int32,
                          device=qweight.device)
    for start in range(0, word_rows, word_chunk):
        stop = min(start + word_chunk, word_rows)
        source = qweight[start * pack_factor : stop * pack_factor]
        # Each AWQ field fits in a byte. Shift in INT32 and narrow into the
        # destination lane, then clear any high bits from adjacent fields.
        codes = torch.empty(
            ((stop - start) * pack_factor, columns),
            dtype=torch.uint8 if bits <= 8 else torch.int32,
            device=qweight.device,
        )
        for logical, source_nibble in enumerate(order):
            codes[:, logical::pack_factor].copy_(source >> (source_nibble * bits))
        if bits != 8:
            codes.bitwise_and_(mask)
        # Widen only one lane at a time for the packed INT32 shifts.
        packed = out[start:stop]
        packed.copy_(codes[::pack_factor])
        for lane in range(1, pack_factor):
            shifted = codes[lane::pack_factor].to(torch.int32)
            shifted.bitwise_left_shift_(lane * bits)
            packed.bitwise_or_(shifted)
            del shifted
        del codes
    return out


def validate_packed_narrow_products(
    packed: torch.Tensor,
    qtype: ScalarType,
    scales: torch.Tensor,
    group_size: int,
    *,
    zeros: Optional[torch.Tensor] = None,
    tile_bytes: int = _PACK_TILE_BYTES,
) -> None:
    """Validate narrow affine/symmetric products from GPTQ-packed codes.

    Matches :func:`validate_narrow_affine_products` and
    :func:`validate_narrow_symmetric_products` over the same group scope and
    operand order, but decodes one bounded row tile at a time.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}.")
    if packed.ndim != 2:
        raise ValueError(f"packed must be 2-D, got shape {tuple(packed.shape)}")
    if packed.dtype != torch.int32:
        raise ValueError(f"packed must be int32, got {packed.dtype}")

    bits = qtype.size_bits
    pack_factor = _pack_factor(qtype)
    rows_available = packed.shape[0] * pack_factor
    group_count = zeros.shape[0] if zeros is not None else scales.shape[0]
    rows = min(rows_available, group_count * group_size)
    if rows == 0:
        return

    rows_per_chunk = _tile_rows(packed.shape[1], tile_bytes)
    full_groups, remainder = divmod(rows, group_size)
    groups = full_groups + (1 if remainder else 0)
    for group in range(groups):
        group_rows = group_size if group < full_groups else remainder
        group_start = group * group_size
        group_stop = group_start + group_rows
        zero_row = zeros[group] if zeros is not None else None

        group_max = None
        row = group_start
        while row < group_stop:
            stop = min(row + rows_per_chunk, group_stop)
            codes = _decode_gptq_rows(packed, bits, row, stop)
            if zero_row is None:
                difference = codes.sub_(int(qtype.bias))
            elif zero_row.dtype == torch.int32 and zero_row.shape == (packed.shape[1],):
                # Machete supplies one INT32 zero per column. The decoded tile
                # is private and subtraction preserves its shape and dtype.
                difference = codes.sub_(zero_row)
            else:
                difference = codes - zero_row.unsqueeze(0)
            del codes
            difference.abs_()
            chunk_max = difference.amax(dim=0)
            del difference
            group_max = chunk_max if group_max is None else torch.maximum(group_max, chunk_max)
            row = stop

        products = group_max.to(scales.dtype) * scales[group]
        if not bool(torch.isfinite(products).all()):
            if zero_row is None:
                raise ValueError(
                    f"Scaled symmetric weight product is not finite in "
                    f"{scales.dtype}; the dequantized weight cannot be "
                    "represented by the kernel."
                )
            raise ValueError(
                f"Scaled zero-point product is not finite in {scales.dtype}; "
                "the dequantized weight cannot be represented by the kernel."
            )


__all__ = [
    "permute_gptq_packed_rows",
    "repack_awq_packed_to_gptq",
    "validate_packed_narrow_products",
]
