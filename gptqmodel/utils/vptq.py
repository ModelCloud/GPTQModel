# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Shared VPTQ helpers: index packing, group layout, and dequantization.

The packed-index layout matches the VPTQ reference implementation
(https://github.com/microsoft/VPTQ, MIT licensed): a row of `n` indices with
`index_bits` bits each (optionally merged with a `res_bits` residual index) is
serialized as one contiguous little-endian bitstream and stored as 32-bit
words. The reference packs `(residual << index_bits) | index` per element.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch


# Elements per block for `pack_vptq_indices`. The streaming packer allocates a
# handful of int64 temporaries per element in a block, so this bounds its peak
# host memory independently of the layer width and row count. int64 inputs
# already occupy eight bytes per element, so they use half the block width to
# keep the transient arithmetic at the same byte ceiling as narrower inputs.
_PACK_BLOCK_ELEMENTS = 1 << 20

# Elements per row block for the windowed unpacker. The two-word window
# allocates two int32 gathers and a residual extraction per element; bounding
# the block keeps those transients independent of the layer width and row
# count while the two int64 outputs are written in place. Inputs that already
# fit in one block keep the one-shot int64 window, which is faster there.
_UNPACK_BLOCK_ELEMENT_CAP = 1 << 21

# Elements per finite-check chunk. The check materializes a boolean mask with
# one byte per element, so bounding the chunk keeps that transient independent
# of the weight matrix size.
_FINITE_CHECK_ELEMENTS = 1 << 23


def vptq_index_bits(num_centroids: int) -> int:
    """Return the number of bits needed to address `num_centroids` entries."""

    if num_centroids < 1:
        raise ValueError(f"VPTQ: `num_centroids` must be positive, got `{num_centroids}`.")
    return int(math.ceil(math.log2(num_centroids)))


def vptq_weight_is_finite(
    weight: torch.Tensor, *, max_elements: int = _FINITE_CHECK_ELEMENTS
) -> bool:
    """Report whether every element of ``weight`` is finite.

    The check runs over bounded slices so the boolean mask never grows with
    the full weight matrix. A 2-D weight is sliced by output row; other
    layouts use the flat slice only when already contiguous so no full-size
    staging copy is introduced.
    """

    if weight.numel() == 0:
        return True
    if weight.dim() == 2:
        columns = max(1, weight.shape[1])
        rows_per_chunk = max(1, max_elements // columns)
        for start in range(0, weight.shape[0], rows_per_chunk):
            chunk = weight[start : start + rows_per_chunk]
            if not bool(torch.isfinite(chunk).all()):
                return False
        return True
    if weight.is_contiguous():
        flat = weight.view(-1)
        for start in range(0, flat.numel(), max_elements):
            if not bool(torch.isfinite(flat[start : start + max_elements]).all()):
                return False
        return True
    return bool(torch.isfinite(weight).all())


def vptq_packed_words(num_elements: int, total_bits: int) -> int:
    """Return the number of 32-bit words needed to pack `num_elements` indices."""

    if num_elements < 0:
        raise ValueError(f"VPTQ: `num_elements` must be non-negative, got `{num_elements}`.")
    if total_bits <= 0:
        raise ValueError(f"VPTQ: `total_bits` must be positive, got `{total_bits}`.")
    return int(math.ceil(num_elements * total_bits / 32))


def vptq_group_setting(
    in_features: int,
    *,
    npercent: float,
    group_size: int,
    group_num: int,
    enable_outlier: bool = True,
) -> Tuple[int, int, int]:
    """Resolve `(outlier_size, group_size, group_num)` for the VPTQ group layout.

    The non-outlier input channels are partitioned into `group_num` contiguous
    groups of `group_size` channels; each group owns one codebook. Exactly one
    of `group_size`/`group_num` may be set; `-1` lets the other one decide.

    With `group_num` the channels left over by the division are added to the
    outlier set so every group keeps exactly `group_size` channels. That is
    only possible while the outlier codebook is part of the layout, so
    `enable_outlier=False` keeps `outlier_size` at zero and lets the last group
    carry the remainder instead (the runtime drops its padding on dequantize).
    Because every group shares one `group_size`, a `group_num` whose ceiling
    division would start a group past the last channel is rejected instead of
    leaving an empty trailing codebook.
    """

    if in_features < 1:
        raise ValueError(f"VPTQ: `in_features` must be positive, got `{in_features}`.")
    if group_size != -1 and group_num != -1:
        raise ValueError("VPTQ: `group_size` and `group_num` cannot both be set.")
    if group_size != -1 and group_size < 1:
        raise ValueError(f"VPTQ: `group_size` must be `-1` or positive, got `{group_size}`.")
    if group_num != -1 and group_num < 1:
        raise ValueError(f"VPTQ: `group_num` must be `-1` or positive, got `{group_num}`.")

    initial_outlier_size = int(math.ceil((npercent / 100.0) * in_features))
    initial_outlier_size = max(0, min(in_features, initial_outlier_size))
    if not enable_outlier:
        initial_outlier_size = 0
    remaining_columns = in_features - initial_outlier_size

    if group_num != -1:
        if group_num > remaining_columns:
            raise ValueError(
                f"VPTQ: `group_num` ({group_num}) exceeds the {remaining_columns} input channels "
                "available for grouped quantization, which would leave empty codebook groups."
            )
        if enable_outlier:
            pad = remaining_columns % group_num
            outlier_size = initial_outlier_size + pad
            resolved_group_size = (in_features - outlier_size) // group_num
        else:
            outlier_size = 0
            resolved_group_size = int(math.ceil(remaining_columns / group_num))
            nonempty_group_num = int(math.ceil(remaining_columns / resolved_group_size))
            if nonempty_group_num != group_num:
                raise ValueError(
                    f"VPTQ: `group_num` ({group_num}) over {remaining_columns} input channels "
                    f"resolves to `group_size` {resolved_group_size}, which would leave empty "
                    f"codebook groups {nonempty_group_num + 1}..{group_num}; set "
                    f"`group_num={nonempty_group_num}` or `group_size={resolved_group_size}` "
                    "with `group_num=-1`."
                )
        resolved_group_num = group_num
    elif group_size != -1:
        outlier_size = initial_outlier_size
        resolved_group_num = int(math.ceil((in_features - outlier_size) / group_size))
        resolved_group_size = group_size
    else:
        outlier_size = initial_outlier_size
        resolved_group_num = 1
        resolved_group_size = in_features - outlier_size

    if resolved_group_num < 1 or resolved_group_size < 1:
        raise ValueError(
            "VPTQ: group configuration leaves no channels to quantize "
            f"(outlier_size={outlier_size}, group_size={resolved_group_size}, group_num={resolved_group_num})."
        )
    return outlier_size, resolved_group_size, resolved_group_num


def vptq_outlier_enabled(
    *,
    npercent: float,
    outlier_vector_len: int,
    outlier_num_centroids: int,
) -> bool:
    """Report whether the configuration carries a usable outlier codebook."""

    return outlier_vector_len > 0 and outlier_num_centroids > 1 and npercent > 0


def vptq_group_for_column(column: int, *, outlier_size: int, group_size: int) -> int:
    """Return the codebook index for an input channel (`0` is the outlier codebook)."""

    if column < 0:
        raise ValueError(f"VPTQ: `column` must be non-negative, got `{column}`.")
    if column < outlier_size:
        return 0
    return 1 + (column - outlier_size) // group_size


def pack_vptq_indices(
    indices: torch.Tensor,
    index_bits: int,
    *,
    res_indices: Optional[torch.Tensor] = None,
    res_bits: int = 0,
) -> torch.Tensor:
    """Pack `indices` (and optional residual indices) into int32 words.

    Both tensors must share a shape `[..., num_elements]`. The returned tensor
    has shape `[..., ceil(num_elements * (index_bits + res_bits) / 32)]`.
    """

    if index_bits <= 0:
        raise ValueError(f"pack_vptq_indices: `index_bits` must be positive, got `{index_bits}`.")
    if res_indices is not None and res_bits <= 0:
        raise ValueError("pack_vptq_indices: `res_bits` must be positive when residual indices are given.")
    if res_indices is None:
        if res_bits:
            raise ValueError("pack_vptq_indices: `res_bits` must be zero when `res_indices` is None.")
        res_bits = 0

    total_bits = index_bits + res_bits
    if total_bits > 32:
        raise ValueError(
            f"pack_vptq_indices: `index_bits` + `res_bits` must be at most 32, got `{total_bits}`."
        )
    num_elements = indices.shape[-1]
    if num_elements == 0:
        return torch.zeros(*indices.shape[:-1], 0, dtype=torch.int32, device=indices.device)

    # Validate on the caller's tensors: an int64 copy would be kept alive for
    # the whole pack and would double the peak for an int32/int8 source.
    index_min, index_max = (
        int(value) for value in torch.stack(torch.aminmax(indices)).tolist()
    )
    if index_min < 0:
        raise ValueError("pack_vptq_indices: `indices` must be non-negative.")
    if index_max >= (1 << index_bits):
        raise ValueError(
            f"pack_vptq_indices: `indices` values exceed the {index_bits}-bit packing range."
        )
    if res_indices is not None:
        if res_indices.shape != indices.shape:
            raise ValueError(
                f"pack_vptq_indices: residual index shape {tuple(res_indices.shape)} "
                f"must match index shape {tuple(indices.shape)}."
            )
        res_min, res_max = (
            int(value) for value in torch.stack(torch.aminmax(res_indices)).tolist()
        )
        if res_min < 0:
            raise ValueError("pack_vptq_indices: `res_indices` must be non-negative.")
        if res_max >= (1 << res_bits):
            raise ValueError(
                f"pack_vptq_indices: `res_indices` values exceed the "
                f"{res_bits}-bit packing range."
            )
    words = vptq_packed_words(num_elements, total_bits)
    # Both streams stay separate: the residual occupies the high bits of the
    # same element, and a shift is linear, so `(index | res << index_bits) << s`
    # is `(index << s) + ((res << index_bits) << s)`. Scattering them
    # separately avoids materializing a full-size merged copy of the indices.
    flat_indices = indices.reshape(-1, num_elements)
    flat_res_indices = (
        res_indices.reshape(-1, num_elements) if res_indices is not None else None
    )
    num_rows = flat_indices.shape[0]
    if total_bits in (4, 8, 16):
        # Fields divide a word evenly. Copy the low field first to zero
        # unused high bits of a partial word. Shift only private int32 storage,
        # reusing it for every remaining main and residual field.
        lanes = 32 // total_bits
        packed = torch.empty(num_rows, words, dtype=torch.int32, device=indices.device)
        rows = max(1, _PACK_BLOCK_ELEMENTS // words)
        scratch = packed.new_empty((min(rows, num_rows), words))
        for start in range(0, num_rows, rows):
            stop = min(start + rows, num_rows)
            out = packed[start:stop]
            tmp = scratch[:stop - start]
            main = flat_indices[start:stop]
            out.copy_(main[:, ::lanes])
            for lane in range(lanes):
                field = main[:, lane::lanes]
                count = field.shape[1]
                if not count:
                    break
                part = tmp[:, :count]
                target = out[:, :count]
                shift = lane * total_bits
                if lane:
                    part.copy_(field).bitwise_left_shift_(shift)
                    target.bitwise_or_(part)
                if flat_res_indices is not None:
                    part.copy_(flat_res_indices[start:stop, lane::lanes]).bitwise_left_shift_(shift + index_bits)
                    target.bitwise_or_(part)
        return packed.reshape(*indices.shape[:-1], words)

    packed = torch.zeros(
        num_rows, words + 1, dtype=torch.int64, device=indices.device
    )
    if num_rows == 0:
        return packed[:, :words].to(torch.int32).reshape(*indices.shape[:-1], words)

    # Word arithmetic instead of expanding every index into one int64 per bit.
    # A `total_bits`-wide element starts inside one 32-bit word and spills into
    # the next, so two scatter-adds per element replace the
    # `2 * 8 * total_bits` bytes of per-bit temporaries (about 256 B per index
    # at the default 12+4 bits). Fields of different elements never overlap, so
    # summing equals OR-ing.
    #
    # The last column absorbs the spill of the final element; it is dropped
    # after the accumulation. Column blocks keep the per-block temporaries
    # bounded, and each block widens only its own slice so an int32/int16 input
    # never keeps a full int64 copy next to the accumulator.
    block_elements = _PACK_BLOCK_ELEMENTS
    if indices.element_size() > 4 or (
        res_indices is not None and res_indices.element_size() > 4
    ):
        block_elements //= 2
    block = max(1, block_elements // max(1, num_rows))
    mask = 0xFFFFFFFF

    def add(packed, values, word_offsets, next_word, shifts, spill):
        # Low 32 bits of `values << shifts`, then the bits that cross into the
        # next word. `shifts == 0` makes the second term zero.
        packed.scatter_add_(
            1, word_offsets.expand_as(values), (values << shifts).bitwise_and_(mask)
        )
        packed.scatter_add_(1, next_word.expand_as(values), values >> spill)

    for start in range(0, num_elements, block):
        stop = min(start + block, num_elements)
        positions = torch.arange(
            start, stop, dtype=torch.int64, device=packed.device
        )
        positions.mul_(total_bits)
        word_offsets = torch.div(positions, 32, rounding_mode="floor")
        next_word = word_offsets + 1
        shifts = torch.remainder(positions, 32)
        # `shifts == 0` for a 32-bit stream; otherwise the values are below
        # `2**total_bits`, so no shift here can reach the int64 sign bit.
        spill = 32 - shifts

        main_block = flat_indices[:, start:stop]
        if main_block.dtype != torch.int64:
            main_block = main_block.to(torch.int64)
        add(packed, main_block, word_offsets, next_word, shifts, spill)
        del main_block
        if flat_res_indices is not None:
            res_block = flat_res_indices[:, start:stop]
            # Only the widened copy is private. An int64 slice still aliases
            # caller storage, so shift it out of place.
            if res_block.dtype == torch.int64:
                res_block = res_block << index_bits
            else:
                res_block = res_block.to(torch.int64).bitwise_left_shift_(index_bits)
            add(packed, res_block, word_offsets, next_word, shifts, spill)
            del res_block

    return packed[:, :words].to(torch.int32).reshape(*indices.shape[:-1], words)


def unpack_vptq_indices(
    packed: torch.Tensor,
    index_bits: int,
    num_elements: int,
    *,
    res_bits: int = 0,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Inverse of :func:`pack_vptq_indices`.

    Returns `(indices, res_indices)`; `res_indices` is `None` when `res_bits`
    is zero.
    """

    if index_bits <= 0:
        raise ValueError(f"unpack_vptq_indices: `index_bits` must be positive, got `{index_bits}`.")
    if num_elements < 0:
        raise ValueError(f"unpack_vptq_indices: `num_elements` must be non-negative, got `{num_elements}`.")

    total_bits = index_bits + res_bits
    if total_bits > 32:
        raise ValueError(
            f"unpack_vptq_indices: `index_bits` + `res_bits` must be at most 32, got `{total_bits}`."
        )
    if num_elements == 0:
        empty = torch.zeros(*packed.shape[:-1], 0, dtype=torch.int64, device=packed.device)
        return empty, (empty.clone() if res_bits > 0 else None)

    if packed.shape[-1] * 32 < num_elements * total_bits:
        raise ValueError(
            f"unpack_vptq_indices: packed tensor holds {packed.shape[-1] * 32} bits, "
            f"need at least {num_elements * total_bits}."
        )

    if 32 % total_bits == 0 and total_bits < 32:
        # Every field fits in one int32 word. Keep the split in int32 and only
        # widen the returned fields; promoting the packed words to int64 first
        # would allocate an extra full-size buffer alongside the results.
        lanes = 32 // total_bits
        shifts = (
            torch.arange(lanes, device=packed.device, dtype=torch.int32) * total_bits
        )
        words = (num_elements + lanes - 1) // lanes
        merged = (
            packed[..., :words].unsqueeze(-1) >> shifts
        ).flatten(-2)[..., :num_elements]
        if res_bits > 0:
            res_mask = (1 << res_bits) - 1
            res_indices = ((merged >> index_bits) & res_mask).to(torch.int64)
        else:
            res_indices = None
        index_mask = (1 << index_bits) - 1
        merged.bitwise_and_(index_mask)
        indices = merged.to(torch.int64)
        return indices, res_indices

    if 32 % total_bits == 0:
        # Every index fits in one word, including the default 12+4 layout.
        # Masking each field below removes the sign extension of int32 words.
        lanes = 32 // total_bits
        shifts = torch.arange(lanes, device=packed.device, dtype=torch.int64) * total_bits
        words = (num_elements + lanes - 1) // lanes
        merged = (packed[..., :words].unsqueeze(-1) >> shifts).flatten(-2)[..., :num_elements]
    else:
        # Read each value from a 64-bit window spanning at most two 32-bit words
        # instead of expanding every packed word into 32 individual bits. The
        # windowed form performs O(num_elements) work per packed row and is
        # substantially faster for the small index counts used by VPTQ layers.
        words = packed.shape[-1]
        rows = packed.numel() // words
        bit_offsets = (
            torch.arange(num_elements, device=packed.device, dtype=torch.int64) * total_bits
        )
        word_offsets = bit_offsets // 32
        next_offsets = (word_offsets + 1).clamp_max(words - 1)
        if rows * num_elements <= _UNPACK_BLOCK_ELEMENT_CAP:
            shifts = bit_offsets % 32
            # Advanced indexing returns private storage, so even INT64 words
            # can be masked in place without changing the packed input.
            merged = packed[..., word_offsets].to(dtype=torch.int64)
            merged.bitwise_and_(0xFFFFFFFF)
            upper = packed[..., next_offsets].to(dtype=torch.int64)
            upper.bitwise_and_(0xFFFFFFFF)
            upper.bitwise_left_shift_(32)
            merged.bitwise_or_(upper)
            del upper
            merged.bitwise_right_shift_(shifts)
            index_mask = (1 << index_bits) - 1
            if res_bits > 0:
                res_mask = (1 << res_bits) - 1
                res_indices = (merged >> index_bits).bitwise_and_(res_mask)
            else:
                res_indices = None
            merged.bitwise_and_(index_mask)
            return merged, res_indices

        shifts = (bit_offsets % 32).to(torch.int32)
        # `hi << (32 - shift)` without an invalid 32-bit shift: shift by
        # `31 - shift` then by one. For shift 0 the two shifts cancel to zero.
        pre_shifts = 31 - shifts
        # Arithmetic right shift sign-extends bits above the low-word window;
        # keep only the bits that came from the source word before OR-ing the
        # high word's contribution.
        low_masks = (
            torch.ones(num_elements, dtype=torch.int64, device=packed.device)
            << (32 - shifts.to(torch.int64))
        ).sub(1).to(torch.int32)
        total_mask = (1 << total_bits) - 1
        index_mask = (1 << index_bits) - 1
        res_mask = (1 << res_bits) - 1 if res_bits > 0 else 0

        out_shape = packed.shape[:-1] + (num_elements,)
        indices = torch.empty(out_shape, dtype=torch.int64, device=packed.device)
        res_indices = (
            torch.empty(out_shape, dtype=torch.int64, device=packed.device)
            if res_bits > 0
            else None
        )
        # The packed tensor is usually contiguous; a non-contiguous caller
        # stages one copy of the source words, still smaller than the outputs.
        flat_packed = packed.reshape(rows, words)
        flat_indices = indices.view(rows, num_elements)
        flat_res_indices = (
            res_indices.view(rows, num_elements) if res_indices is not None else None
        )
        rows_per_chunk = max(1, _UNPACK_BLOCK_ELEMENT_CAP // max(1, num_elements))
        for row_start in range(0, rows, rows_per_chunk):
            row_stop = min(rows, row_start + rows_per_chunk)
            # A packed int64 view is copied before masking so the caller's
            # tensor stays immutable; the low 32 bits hold each word.
            chunk = flat_packed[row_start:row_stop]
            if chunk.dtype != torch.int32:
                chunk = chunk.to(torch.int32)
            low = chunk[:, word_offsets]
            high = chunk[:, next_offsets]
            low.bitwise_right_shift_(shifts)
            low.bitwise_and_(low_masks)
            high.bitwise_left_shift_(pre_shifts)
            high.bitwise_left_shift_(1)
            low.bitwise_or_(high)
            del high
            low.bitwise_and_(total_mask)
            if res_bits > 0:
                res_chunk = low >> index_bits
                res_chunk.bitwise_and_(res_mask)
                flat_res_indices[row_start:row_stop].copy_(res_chunk)
                del res_chunk
            low.bitwise_and_(index_mask)
            flat_indices[row_start:row_stop].copy_(low)
        return indices, res_indices

    index_mask = (1 << index_bits) - 1
    if res_bits > 0:
        res_mask = (1 << res_bits) - 1
        res_indices = (merged >> index_bits).bitwise_and_(res_mask)
    else:
        res_indices = None
    # Reuse the merged buffer for the main field instead of allocating a third
    # full-size int64 tensor while the residual field is still live.
    merged.bitwise_and_(index_mask)
    indices = merged
    return indices, res_indices
