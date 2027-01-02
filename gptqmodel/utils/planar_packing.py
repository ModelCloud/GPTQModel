# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Split-plane (planar) bit packing for the GPTQ `gptq_p` checkpoint format.

A logical `b`-bit code is stored as word-aligned bit planes whose widths each
divide 32, so every packed word contains whole fields and no code straddles a
word boundary (unlike the continuous 3-bit layout):

- 2-bit = single 2-bit plane (bit-identical to the continuous 2-bit layout)
- 3-bit = 2-bit low plane + 1-bit high plane
- 4-bit = single 4-bit plane (bit-identical to the continuous 4-bit layout)
- 5-bit = 4-bit low plane + 1-bit high plane
- 6-bit = 4-bit low plane + 2-bit high plane
- 7-bit = 4-bit low plane + 2-bit mid plane + 1-bit top plane
- 8-bit = single 8-bit plane (bit-identical to the continuous 8-bit layout)

For every 32 consecutive logical codes the planes are stored adjacently as
`bits` int32 words: first the low-plane words, then the higher planes. Within a
plane of width `w`, word `i` holds codes `[i*(32//w), (i+1)*(32//w))` at shifts
`w*j`, matching the row-major `[bits, pack_factor]` convention of the 2/4/8-bit
packers. The layout fills exactly `ceil(n * bits / 32)` words, so qweight and
qzeros keep their standard GPTQ shapes.
"""

from typing import Tuple

import torch


# Bit widths that have no continuous layout and are always stored planar.
PLANAR_BITS: Tuple[int, ...] = (5, 6, 7)
# All bit widths the planar (gptq_p) layout supports.
PLANAR_FORMAT_BITS: Tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)

# bits -> ((plane_width, bit_offset), ...) ordered low to high. Single-plane
# widths (2/4/8) produce words bit-identical to the continuous layout.
_PLANES = {
    2: ((2, 0),),
    3: ((2, 0), (1, 2)),
    4: ((4, 0),),
    5: ((4, 0), (1, 4)),
    6: ((4, 0), (2, 4)),
    7: ((4, 0), (2, 4), (1, 6)),
    8: ((8, 0),),
}

_WORD_BITS = 32
# Bound transient pack storage to one small tile of int32 input codes.
_PACK_TILE_BYTES = 8 * 1024 * 1024
# Bound transient decode storage to one small tile of the int32 result.
_UNPACK_TILE_BYTES = 8 * 1024 * 1024


def _require_planar_bits(bits: int) -> None:
    if bits not in _PLANES:
        raise ValueError(f"planar packing supports bits {PLANAR_FORMAT_BITS}, got bits={bits}")


def _require_int32_words(pack_dtype: torch.dtype) -> None:
    if pack_dtype != torch.int32:
        raise NotImplementedError(f"planar packing expects 32-bit packed words, got pack_dtype={pack_dtype}.")


def planar_pack_rows(values: torch.Tensor, bits: int, *, pack_dtype: torch.dtype = torch.int32) -> torch.Tensor:
    """Pack `[n, cols]` logical codes along dim 0 into `[n * bits // 32, cols]` int32 words."""
    _require_planar_bits(bits)
    _require_int32_words(pack_dtype)
    n, cols = values.shape
    if n % _WORD_BITS != 0:
        raise ValueError(f"planar packing expects rows divisible by 32, got shape {tuple(values.shape)}")

    blocks = n // _WORD_BITS
    result = torch.empty((blocks * bits, cols), dtype=torch.int32, device=values.device)
    if result.numel() == 0:
        return result

    # Pack in int32 row-block tiles.  Each tile writes directly into its
    # destination rows, so only one bounded tile of the input and plane
    # intermediates is live at once.  Fields are disjoint, so int32 wrapping
    # addition preserves every packed bit.
    bytes_per_block = _WORD_BITS * cols * result.element_size()
    tile_blocks = max(1, min(blocks, _PACK_TILE_BYTES // bytes_per_block))
    planes = []
    for width, offset in _PLANES[bits]:
        pack_factor = _WORD_BITS // width
        shifts = torch.arange(pack_factor, dtype=torch.int32, device=values.device).view(1, 1, pack_factor, 1) * width
        planes.append((width, offset, pack_factor, shifts))

    for start in range(0, blocks, tile_blocks):
        stop = min(start + tile_blocks, blocks)
        tile = stop - start
        src = values[start * _WORD_BITS : stop * _WORD_BITS].reshape(tile, _WORD_BITS, cols)
        if src.dtype != torch.int32:
            src = src.to(torch.int32)
        dst = result[start * bits : stop * bits].reshape(tile, bits, cols)
        row = 0
        for width, offset, pack_factor, shifts in planes:
            codes = (src.reshape(tile, width, pack_factor, cols) >> offset) & ((1 << width) - 1)
            packed = (codes << shifts).sum(dim=2, dtype=torch.int32)
            dst[:, row : row + width] = packed
            row += width
    return result


def planar_unpack_rows(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack `[n * bits // 32, cols]` int32 words back to `[n, cols]` int32 logical codes."""
    _require_planar_bits(bits)
    _require_int32_words(packed.dtype)
    rows, cols = packed.shape
    if rows % bits != 0:
        raise ValueError(
            f"planar {bits}-bit qweight expects rows divisible by {bits}, got shape {tuple(packed.shape)}"
        )

    blocks = rows // bits
    result = torch.empty((blocks * _WORD_BITS, cols), dtype=torch.int32, device=packed.device)
    if result.numel() == 0:
        return result

    # Decode directly into int32 tiles. The old int64 path materialized the
    # widened words, plane codes, and result at once, using many multiples of
    # the returned int32 matrix as transient storage.
    bytes_per_block = _WORD_BITS * cols * result.element_size()
    tile_blocks = max(1, min(blocks, _UNPACK_TILE_BYTES // bytes_per_block))
    planes = []
    for width, offset in _PLANES[bits]:
        pack_factor = _WORD_BITS // width
        shifts = torch.arange(pack_factor, dtype=torch.int32, device=packed.device).view(1, 1, pack_factor, 1) * width
        planes.append((width, offset, shifts))

    for start in range(0, blocks, tile_blocks):
        stop = min(start + tile_blocks, blocks)
        tile = stop - start
        words = packed[start * bits : stop * bits].reshape(tile, bits, cols)
        out = result[start * _WORD_BITS : stop * _WORD_BITS].reshape(tile, _WORD_BITS, cols)
        row = 0
        for plane_index, (width, offset, shifts) in enumerate(planes):
            codes = torch.bitwise_right_shift(words[:, row : row + width].unsqueeze(2), shifts)
            codes.bitwise_and_((1 << width) - 1)
            if offset:
                codes.bitwise_left_shift_(offset)
            codes = codes.reshape(tile, _WORD_BITS, cols)
            if plane_index == 0:
                out.copy_(codes)
            else:
                out.bitwise_or_(codes)
            del codes
            row += width
    return result


def planar_decode_rows(packed: torch.Tensor, row_ids: torch.Tensor, bits: int) -> torch.Tensor:
    """Decode only `row_ids` logical rows from `[n * bits // 32, cols]` int32 words.

    Equivalent to ``planar_unpack_rows(packed, bits).index_select(0, row_ids)``
    but reads only the words that back the requested rows, so a lookup of a few
    rows does not materialize the whole table. Every plane word holds whole
    fields, so a row is decoded from at most one word per plane.
    """
    _require_planar_bits(bits)
    _require_int32_words(packed.dtype)
    rows, cols = packed.shape
    if rows % bits != 0:
        raise ValueError(
            f"planar {bits}-bit qweight expects rows divisible by {bits}, got shape {tuple(packed.shape)}"
        )
    if row_ids.numel() == 0:
        return torch.empty((0, cols), dtype=torch.int32, device=packed.device)

    block_ids = torch.div(row_ids, _WORD_BITS, rounding_mode="floor").to(torch.long)
    offsets = row_ids.remainder(_WORD_BITS).to(torch.long)

    codes = torch.zeros((row_ids.numel(), cols), dtype=torch.int64, device=packed.device)
    plane_row = 0
    for width, bit_offset in _PLANES[bits]:
        pack_factor = _WORD_BITS // width
        word_ids = block_ids * bits + plane_row + torch.div(offsets, pack_factor, rounding_mode="floor")
        shifts = (offsets.remainder(pack_factor) * width).view(-1, 1)
        values = packed.index_select(0, word_ids).to(torch.int64)
        codes |= ((values >> shifts) & ((1 << width) - 1)) << bit_offset
        plane_row += width

    return codes.to(torch.int32)


def planar_pack_cols(values: torch.Tensor, bits: int, *, pack_dtype: torch.dtype = torch.int32) -> torch.Tensor:
    """Pack `[rows, n]` logical codes along dim 1 into `[rows, n * bits // 32]` int32 words."""
    _require_planar_bits(bits)
    _require_int32_words(pack_dtype)
    rows, n = values.shape
    if n % _WORD_BITS != 0:
        raise ValueError(f"planar packing expects columns divisible by 32, got shape {tuple(values.shape)}")

    blocks = n // _WORD_BITS
    result = torch.empty((rows, blocks * bits), dtype=torch.int32, device=values.device)
    if result.numel() == 0:
        return result

    # Pack column groups directly in row tiles.  This avoids the full
    # transposed input and transposed result copies that the old wrapper built.
    bytes_per_row = n * result.element_size()
    tile_rows = max(1, min(rows, _PACK_TILE_BYTES // bytes_per_row))
    planes = []
    for width, offset in _PLANES[bits]:
        pack_factor = _WORD_BITS // width
        shifts = torch.arange(pack_factor, dtype=torch.int32, device=values.device).view(1, 1, 1, pack_factor) * width
        planes.append((width, offset, pack_factor, shifts))

    dst_view = result.reshape(rows, blocks, bits)
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        tile = stop - start
        src = values[start:stop].reshape(tile, blocks, _WORD_BITS)
        if src.dtype != torch.int32:
            src = src.to(torch.int32)
        dst = dst_view[start:stop]
        row = 0
        for width, offset, pack_factor, shifts in planes:
            codes = (src.reshape(tile, blocks, width, pack_factor) >> offset) & ((1 << width) - 1)
            packed = (codes << shifts).sum(dim=3, dtype=torch.int32)
            dst[:, :, row : row + width] = packed
            row += width
    return result


def planar_unpack_cols(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack `[rows, n * bits // 32]` int32 words back to `[rows, n]` int32 logical codes."""
    _require_planar_bits(bits)
    _require_int32_words(packed.dtype)
    rows, cols = packed.shape
    if cols % bits != 0:
        raise ValueError(
            f"planar {bits}-bit qzeros expects columns divisible by {bits}, got shape {tuple(packed.shape)}"
        )

    blocks = cols // bits
    result = torch.empty((rows, blocks * _WORD_BITS), dtype=torch.int32, device=packed.device)
    if result.numel() == 0:
        return result

    # Decode directly into int32 row tiles.  This avoids the full transposed
    # input copy, the full transposed unpacked plane, and the second transpose
    # copy that the old row-wrapper path materialized.
    bytes_per_row = blocks * _WORD_BITS * result.element_size()
    tile_rows = max(1, min(rows, _UNPACK_TILE_BYTES // bytes_per_row))
    planes = []
    for width, offset in _PLANES[bits]:
        pack_factor = _WORD_BITS // width
        shifts = torch.arange(pack_factor, dtype=torch.int32, device=packed.device).view(1, 1, 1, pack_factor) * width
        planes.append((width, offset, shifts))

    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        tile = stop - start
        words = packed[start:stop].reshape(tile, blocks, bits)
        out = result[start:stop].reshape(tile, blocks, _WORD_BITS)
        row = 0
        for plane_index, (width, offset, shifts) in enumerate(planes):
            codes = torch.bitwise_right_shift(words[:, :, row : row + width].unsqueeze(3), shifts)
            codes.bitwise_and_((1 << width) - 1)
            if offset:
                codes.bitwise_left_shift_(offset)
            codes = codes.reshape(tile, blocks, _WORD_BITS)
            if plane_index == 0:
                out.copy_(codes)
            else:
                out.bitwise_or_(codes)
            del codes
            row += width
    return result
