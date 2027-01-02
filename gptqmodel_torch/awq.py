# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# AWQ reference: MIT Han Lab, MIT License, https://github.com/mit-han-lab/llm-awq

"""AWQ checkpoint packing and decoding using PyTorch tensors."""

import math
import sys
from functools import partial

import torch

from .decode_dtype import (
    decode_dtype_for_activation,
    decode_dtype_for_extremes,
    minimum_decode_dtype,
    scale_magnitude_extremes,
)
from .nn import fixed_row_projection, linear_with_checkpoint_bias


AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]
AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


_AWQ_AFFINE_TILE_ELEMENTS = 1 << 20
_AWQ_COLUMN_TILE_BYTES = 16 << 20


def _pack_contiguous(values: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack the final dimension as a continuous little-endian bit stream."""
    if bits not in range(2, 9):
        raise ValueError(f"AWQ packing requires 2 through 8 bits, got {bits}")
    count = values.shape[-1]
    if (
        (bits == 8 or (bits in (2, 4) and count % (32 // bits) != 0))
        and sys.byteorder == "little"
        and values.device.type in ("cpu", "cuda")
        and values.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    ):
        # Pack within bytes to avoid a full INT32 field plane for partial words.
        # Only the last byte can have missing fields, and lane zero initializes it.
        per_byte = 8 // bits
        nbytes = (count + per_byte - 1) // per_byte
        words = torch.empty((*values.shape[:-1], (nbytes + 3) // 4), dtype=torch.int32, device=values.device)
        lanes = words.view(torch.uint8)
        if nbytes % 4:
            lanes[..., nbytes:].zero_()
        lanes = lanes[..., :nbytes]
        if bits == 8:
            lanes.copy_(values)
            return words

        # Tile along the byte axis so even a single long vector can reuse
        # scratch. Only lane zero is guaranteed to reach the final byte.
        mask = (1 << bits) - 1
        tile_bytes = max(1, _AWQ_COLUMN_TILE_BYTES // max(1, math.prod(values.shape[:-1])))
        scratch = torch.empty_like(lanes[..., :tile_bytes], memory_format=torch.contiguous_format)
        for start in range(0, nbytes, tile_bytes):
            stop = start + tile_bytes
            target = lanes[..., start:stop]
            target.copy_(values[..., start * per_byte : stop * per_byte : per_byte])
            target.bitwise_and_(mask)
            for lane in range(1, per_byte):
                source = values[..., start * per_byte + lane : stop * per_byte : per_byte]
                field = scratch[..., :source.shape[-1]].copy_(source)
                field.bitwise_and_(mask).bitwise_left_shift_(lane * bits)
                target[..., :field.shape[-1]].bitwise_or_(field)
        return words
    if bits in (2, 4) and count % (32 // bits) == 0:
        # Complete words match the column packer's natural lane order.
        # Give a vector one row per word so its scratch is tiled as well.
        if values.ndim == 1:
            rows = values.reshape(-1, 32 // bits)
            return pack_awq_columns(rows, bits).flatten()
        return pack_awq_columns(values, bits)

    leading = values.shape[:-1]
    if count == 0:
        return torch.empty((*leading, 0), dtype=torch.int32, device=values.device)
    word_count = math.ceil(count * bits / 32)
    words = torch.empty((*leading, word_count), dtype=torch.int32, device=values.device)

    # Each packed word reads one slice of every 32-code block. Stride that
    # view directly over ``values`` so no full-width INT32 copy of the codes
    # is materialized; only the per-word INT32 fields are copied and masked.
    full_blocks, remainder = divmod(count, 32)
    s_last = values.stride(-1)
    full_codes = (
        torch.as_strided(
            values,
            (*leading, full_blocks, 32),
            (*values.stride()[:-1], 32 * s_last, s_last),
            values.storage_offset(),
        )
        if full_blocks
        else None
    )
    # Read only the fields present in the final block. The missing fields
    # contribute zero, so neither the input nor the packed words need padding.
    tail_codes = values[..., full_blocks * 32 :]

    mask = (1 << bits) - 1
    for word in range(min(bits, word_count)):
        bit_start = word * 32
        first_code = bit_start // bits
        last_code = math.ceil((bit_start + 32) / bits)
        shifts = torch.arange(first_code, last_code, dtype=torch.int32, device=values.device)
        shifts.mul_(bits).sub_(bit_start)
        left = shifts.clamp_min(0)
        right = (-shifts).clamp_min(0)
        word_out = words[..., word::bits]
        if full_codes is not None:
            fields = full_codes[..., first_code:last_code].to(dtype=torch.int32, copy=True)
            fields.bitwise_and_(mask)
            fields.bitwise_left_shift_(left)
            fields.bitwise_right_shift_(right)
            torch.sum(fields, dim=-1, dtype=torch.int32, out=word_out[..., :full_blocks])
            del fields
        if first_code < remainder:
            fields = tail_codes[..., first_code:last_code].to(dtype=torch.int32, copy=True)
            fields.bitwise_and_(mask)
            fields.bitwise_left_shift_(left[:fields.shape[-1]])
            fields.bitwise_right_shift_(right[:fields.shape[-1]])
            torch.sum(fields, dim=-1, dtype=torch.int32, out=word_out[..., full_blocks])
            del fields
    return words


def pack_awq(iweights: torch.Tensor, izeros: torch.Tensor, bits: int):
    """Pack natural AWQ codes while retaining the established INT4 layout."""
    if bits == 4:
        # The classic layout is one int32 per eight codes. Pack it directly
        # instead of materializing the padded int64 bit-stream used by the
        # generic 2..8-bit path.
        if iweights.shape[-1] % 8 != 0 or izeros.shape[-1] % 8 != 0:
            raise ValueError("INT4 AWQ packing requires the packed dimension to be divisible by 8.")
        return (
            pack_awq_columns(iweights, bits, order=AWQ_ORDER),
            pack_awq_columns(izeros, bits, order=AWQ_ORDER),
        )
    return _pack_contiguous(iweights, bits), _pack_contiguous(izeros, bits)


def pack_awq_columns(
    codes: torch.Tensor,
    bits: int,
    order=None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack code columns into 32-bit words with the classic shift/OR order.

    ``codes`` is ``[rows, columns]``; every ``32 // bits`` consecutive columns
    collapse into one output word.  ``order`` optionally permutes the codes
    inside each group (the AWQ ``[0, 2, 4, 6, 1, 3, 5, 7]`` interleave).
    Codes are widened and masked before shifting so no field spills into its
    neighbors. Any trailing columns that do not fill a whole group are
    ignored, mirroring the loop that iterates ``range(columns // pack_num)``.
    """

    if codes.dim() < 2:
        raise ValueError(f"codes must have at least two dimensions, got shape={tuple(codes.shape)}")
    pack_num = 32 // bits
    leading_shape = codes.shape[:-1]
    columns = codes.shape[-1] // pack_num
    shape = (*leading_shape, columns)
    if out is None:
        packed = torch.empty(shape, dtype=torch.int32, device=codes.device)
    else:
        if tuple(out.shape) != shape or out.dtype != torch.int32 or out.device != codes.device:
            raise ValueError(
                f"out must be int32 shape={shape} on {codes.device}, got "
                f"{out.dtype} shape={tuple(out.shape)} on {out.device}"
            )
        packed = out
    if packed.numel() == 0:
        return packed

    # Keep the source strided, including transposed checkpoint codes. Seed
    # each output tile directly from its first lane and reuse one scratch tile.
    row_bytes = packed[0].numel() * packed.element_size()
    tile_rows = max(1, _AWQ_COLUMN_TILE_BYTES // row_bytes)
    # The destination may be a non-contiguous result slice; the scratch tile
    # stays contiguous so its layout does not inherit a strided view.
    lane_buffer = torch.empty(
        packed[:tile_rows].shape, dtype=packed.dtype, device=packed.device
    )
    lanes = range(pack_num)
    mask = (1 << bits) - 1
    for start in range(0, packed.shape[0], tile_rows):
        target = packed[start : start + tile_rows]
        scratch = lane_buffer[:target.shape[0]]
        for index in lanes:
            lane = index if order is None else lanes[order[index]]
            field = scratch if index else target
            field.copy_(codes[start : start + tile_rows, ..., lane : columns * pack_num : pack_num])
            field.bitwise_and_(mask)
            if index:
                field.bitwise_left_shift_(index * bits)
                target.bitwise_or_(field)
    return packed


def _awq_round_quotient(numerator: torch.Tensor, divisor: torch.Tensor) -> torch.Tensor:
    """Round codes before narrowing can create a false half-step."""
    dtype = torch.promote_types(torch.promote_types(numerator.dtype, divisor.dtype), torch.float32)
    if dtype != torch.float32 or torch.float32 not in (numerator.dtype, divisor.dtype):
        quotient = numerator.to(dtype=dtype, copy=True)
        return quotient.div_(divisor).round_()

    # FP32 operands can lie sufficiently close to a midpoint that even FP32
    # division lands on the tie. Keep the wider scratch bounded for full weights.
    device = numerator.device
    wide_device = device if device.type in ("cpu", "cuda") else "cpu"
    tile_elements = 1 << 20
    if numerator.numel() <= tile_elements:
        quotient = numerator.to(device=wide_device, dtype=torch.float64)
        return quotient.div_(divisor.to(wide_device)).round_().to(device=device, dtype=dtype)

    result = torch.empty_like(numerator, dtype=dtype)
    tile_rows = max(1, tile_elements // numerator[0].numel())
    # Slice a matching leading dimension with the numerator instead of
    # broadcasting the divisor to the full tile, so a device move does not
    # materialize a full-width divisor copy.
    tile_divisor = divisor.ndim > 0 and divisor.shape[0] == numerator.shape[0]
    for start in range(0, numerator.shape[0], tile_rows):
        rows = slice(start, start + tile_rows)
        quotient = numerator[rows].to(device=wide_device, dtype=torch.float64)
        divisor_rows = divisor[rows] if tile_divisor else divisor
        result[rows].copy_(quotient.div_(divisor_rows.to(wide_device)).round_())
        del quotient
    return result


def awq_affine_codes(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_index: torch.Tensor | int,
    max_code: int,
    *,
    weight_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Round zero-centered integers on the stored AWQ scale grid.

    Weight is [out_features, in_features]. Scales and zeros are [out_features,
    groups]. A group-index tensor maps input columns to groups. An integer
    specifies the number of consecutive columns in each regular group. The
    quotient is rounded at the source operands' precision: an FP32 weight and
    scale can round onto a false half-step in FP32, so they divide in FP64.
    """
    dtype = torch.promote_types(torch.promote_types(weight_dtype, scales.dtype), torch.float32)
    if isinstance(group_index, int):
        groups, tail = divmod(weight.shape[1], group_index)
        if not tail and groups <= min(scales.shape[1], zeros.shape[1]):
            grouped = weight.reshape(weight.shape[0], groups, group_index)
            codes = _awq_round_quotient(grouped, scales[:, :groups].unsqueeze(-1)).to(dtype=dtype)
            codes.add_(zeros[:, :groups].to(dtype).unsqueeze(-1)).clamp_(0, max_code)
            return codes.reshape(weight.shape)
        group_index = torch.arange(weight.shape[1], device=weight.device) // group_index

    if weight.ndim != 2:
        codes = _awq_round_quotient(weight, scales.index_select(1, group_index)).to(dtype=dtype)
        return codes.add_(zeros.to(dtype).index_select(1, group_index)).clamp_(0, max_code)

    # An irregular group index maps every input column. Tile the rows so the
    # gathered divisor and zero-point planes stay bounded by one tile instead
    # of materializing two full [out_features, in_features] copies.
    out_features, in_features = weight.shape
    tile_rows = max(1, _AWQ_AFFINE_TILE_ELEMENTS // max(in_features, 1))
    if out_features <= tile_rows:
        codes = _awq_round_quotient(weight, scales.index_select(1, group_index)).to(dtype=dtype)
        return codes.add_(zeros.to(dtype).index_select(1, group_index)).clamp_(0, max_code)

    codes = torch.empty(weight.shape, dtype=dtype, device=weight.device)
    for start in range(0, out_features, tile_rows):
        stop = min(start + tile_rows, out_features)
        rows = slice(start, stop)
        divisor = scales[rows].index_select(1, group_index)
        tile = _awq_round_quotient(weight[rows], divisor)
        if tile.dtype != dtype:
            tile = tile.to(dtype=dtype)
        tile.add_(zeros[rows].to(dtype).index_select(1, group_index)).clamp_(0, max_code)
        codes[rows].copy_(tile)
        del tile
    return codes


def _unpack_columnwise(
    qtensor: torch.Tensor,
    bits: int,
    count: int = None,
    dtype: torch.dtype = None,
    shifts: torch.Tensor = None,
) -> torch.Tensor:
    """Unpack continuous words, including codes that cross word boundaries.

    ``dtype`` selects the integer width of the returned codes and defaults to
    ``torch.int64``, which the packing paths keep for their widened bit-stream
    arithmetic.  ``dequantize_gemm`` requests ``torch.int32``: a code is at most
    eight bits wide, so the wider default only doubled the traffic of the
    largest transient allocation in the AWQ forward.

    ``shifts`` overrides the four-bit extraction offsets, in output-column
    order. Passing the AWQ reverse order as the offsets emits the codes already
    in natural column order, which removes the separate column gather.
    """
    if bits not in range(2, 9):
        raise ValueError(f"AWQ unpacking requires 2 through 8 bits, got {bits}")
    if bits == 4:
        if shifts is None:
            shifts = torch.arange(0, 32, bits, device=qtensor.device)
        if qtensor.device.type == "npu":
            shifts = shifts.to(torch.int64)
            divisors = torch.pow(torch.full_like(shifts, 2), shifts)
            unpacked = torch.floor_divide(qtensor[:, :, None].to(torch.int64), divisors[None, None, :])
        else:
            if dtype is not None:
                shifts = shifts.to(dtype)
            unpacked = torch.bitwise_right_shift(qtensor[:, :, None], shifts[None, None, :])
        # Masking in place avoids a second tile-sized allocation.
        unpacked = unpacked.view(qtensor.shape[0], -1)
        unpacked.bitwise_and_(15)
        unpacked = unpacked[..., :count] if count is not None else unpacked
        return unpacked if dtype is None else unpacked.to(dtype)
    count = count or (qtensor.shape[-1] * 32 // bits)
    if (
        bits in (2, 8)
        and dtype in (None, torch.int32, torch.int64)
        and qtensor.dtype == torch.int32
        and qtensor.device.type in ("cpu", "cuda")
        and qtensor.shape[-1] == (count * bits + 31) // 32
    ):
        # Every code fits inside one word. Write directly in natural order,
        # even for transposed checkpoints, and trim the final padding lanes.
        dtype = dtype or torch.int64
        offsets = torch.arange(0, 32, bits, dtype=torch.int32, device=qtensor.device)
        codes = torch.empty((*qtensor.shape, 32 // bits), dtype=dtype, device=qtensor.device)
        torch.bitwise_right_shift(qtensor.unsqueeze(-1), offsets, out=codes)
        return codes.bitwise_and_((1 << bits) - 1).flatten(-2)[..., :count]
    blocks = math.ceil(count / 32)
    words = torch.zeros((*qtensor.shape[:-1], blocks * bits), dtype=torch.int64, device=qtensor.device)
    packed_words = words[..., : qtensor.shape[-1]]
    packed_words.copy_(qtensor)
    packed_words.bitwise_and_(0xFFFFFFFF)
    words = words.view(*qtensor.shape[:-1], blocks, bits)
    codes = torch.empty((*qtensor.shape[:-1], blocks, 32), dtype=dtype or torch.int64, device=qtensor.device)
    mask = (1 << bits) - 1
    for index in range(32):
        bit = index * bits
        word, shift = divmod(bit, 32)
        value = words[..., word] >> shift
        if shift + bits > 32:
            value |= words[..., word + 1] << (32 - shift)
        codes[..., index] = value & mask
    return codes.flatten(-2)[..., :count]


def unpack_awq(qweight: torch.Tensor, qzeros: torch.Tensor, bits: int, count: int = None):
    # unpacking columnwise
    iweights = _unpack_columnwise(qweight, bits, count)

    # unpacking columnwise
    if qzeros is not None:
        izeros = _unpack_columnwise(qzeros, bits, count)
    else:
        izeros = qzeros

    return iweights, izeros


def reverse_awq_order(iweights: torch.Tensor, izeros: torch.Tensor, bits: int):
    if bits != 4:
        return iweights, izeros
    reverse_order_tensor = torch.arange(
        iweights.shape[-1],
        dtype=torch.int32,
        device=iweights.device,
    )
    reverse_order_tensor = reverse_order_tensor.view(-1, 32 // bits)
    reverse_order_tensor = reverse_order_tensor[:, AWQ_REVERSE_ORDER]
    reverse_order_tensor = reverse_order_tensor.view(-1)

    if izeros is not None:
        izeros = izeros[:, reverse_order_tensor]
    iweights = iweights[:, reverse_order_tensor]

    return iweights, izeros


def _derive_awq_shifts(device: torch.device, bits: int) -> torch.Tensor:
    """Derive the offsets on ``device`` without reading host memory.

    Used where a host-to-device copy is impossible: a CUDA-graph capture and a
    ``torch.compile`` trace. The arithmetic is only enqueued, so the caller must
    not publish the result before the stream has run it.
    """

    # `AWQ_REVERSE_ORDER[j] == j // 2 + 4 * (j % 2)` for the eight lanes, so
    # this reproduces `[lane * bits for lane in AWQ_REVERSE_ORDER]` without
    # reading a host constant on the device.
    lanes = torch.arange(8, device=device, dtype=torch.int64)
    return bits * (lanes // 2) + (4 * bits) * (lanes % 2)


# Upper bound on one tile of INT32 codes inside `dequantize_gemm`. The tile is
# what keeps the transient footprint of a wide layer proportional to the
# reconstructed weight instead of a multiple of it; 8 MiB keeps the extra
# allocations far below the matmul operand while leaving enough rows per tile
# that the launch overhead stays negligible.
_AWQ_DEQUANT_TILE_BYTES = 8 * 1024 * 1024


def dequantize_gemm(qweight, qzeros, scales, bits, group_size, *, shifts=None, tile_bytes=_AWQ_DEQUANT_TILE_BYTES):
    """Reconstruct the dense AWQ weight ``[in_features, out_features]``.

    The reconstruction is tiled over input rows, and each group broadcasts its
    single scale and zero-point row instead of expanding both to
    ``[in_features, out_features]`` with ``repeat_interleave``. That keeps the
    per-call scratch bounded by one tile: the previous implementation allocated
    several full-size INT64/INT32 copies per forward, which is why one 4096x4096
    four-bit layer needed 448 MiB of transient memory for a 32 MiB weight.

    The returned tensor is the matmul operand for the current call only. Nothing
    is cached, so no dequantized weight outlives the operation that consumes it.
    """
    if qzeros is None:
        raise ValueError("dequantize_gemm requires packed AWQ zero points")

    in_features = qweight.shape[0]
    out_features = scales.shape[-1]
    device = qweight.device
    # `group_size <= 0` is the per-channel layout: one group spans every row.
    group = in_features if group_size is None or int(group_size) <= 0 else int(group_size)
    num_groups = scales.shape[0]
    if num_groups == 0:
        raise ValueError("dequantize_gemm requires at least one scale group")

    # Folding the AWQ reverse order into the extraction offsets returns both the
    # codes and the zero points in natural column order, so neither needs the
    # full-size column gather that `reverse_awq_order` performs.
    if bits == 4 and shifts is None:
        shifts = _derive_awq_shifts(device, bits)

    # Zero points hold one row per group, so they stay small when unpacked once.
    izeros = _unpack_columnwise(qzeros, bits, out_features, dtype=torch.int32, shifts=shifts)

    weight = torch.empty((in_features, out_features), dtype=scales.dtype, device=device)
    # Align tiles when a whole group fits. Larger groups are split into
    # bounded row tiles and use the per-group broadcast below.
    rows_per_tile = max(1, tile_bytes // (out_features * 4))
    if rows_per_tile >= group:
        rows_per_tile = (rows_per_tile // group) * group
    group_covered_rows = num_groups * group
    # `out=` is rejected while an input tracks gradients; the explicit
    # expression keeps a trainable scale usable.
    fused_write = not (torch.is_grad_enabled() and scales.requires_grad)

    for start in range(0, in_features, rows_per_tile):
        stop = min(start + rows_per_tile, in_features)
        # `_unpack_columnwise` already masks every code to `maxq`.
        codes = _unpack_columnwise(qweight[start:stop], bits, out_features, dtype=torch.int32, shifts=shifts)

        if start % group == 0 and (stop - start) % group == 0 and stop <= group_covered_rows:
            tiles = (stop - start) // group
            first_group = start // group
            # `reshape` also accepts the sliced view that a packed word count
            # above `out_features` produces, where `view` would refuse.
            block = codes.reshape(tiles, group, out_features)
            block.sub_(izeros[first_group : first_group + tiles].unsqueeze(1))
            target = weight[start:stop].reshape(tiles, group, out_features)
            if fused_write:
                torch.mul(block, scales[first_group : first_group + tiles].unsqueeze(1), out=target)
            else:
                target.copy_(block * scales[first_group : first_group + tiles].unsqueeze(1))
            del block, codes
            continue

        # Partial groups (including groups larger than the tile budget) and
        # rows past the last group broadcast one group row at a time.
        first_group = min(start // group, num_groups - 1)
        last_group = min((stop - 1) // group, num_groups - 1)
        for group_index in range(first_group, last_group + 1):
            group_start = group_index * group
            # The last group also covers a tail of rows that does not fill it.
            group_stop = in_features if group_index == num_groups - 1 else min(group_start + group, in_features)
            lo = max(start, group_start)
            hi = min(stop, group_stop)
            if lo >= hi:
                continue
            block = codes[lo - start : hi - start]
            if fused_write:
                block.sub_(izeros[group_index])
                torch.mul(block, scales[group_index], out=weight[lo:hi])
            else:
                # Backward saves these integer differences for the scale
                # gradient. A later in-place update to another codes view
                # would invalidate the saved tensor through its version counter.
                block = block - izeros[group_index]
                weight[lo:hi] = block * scales[group_index]
        del block, codes

    return weight


def awq_decode_dtype(scales, bits, activation_dtype=None):
    """Choose a range-safe decode without changing the checkpoint tensor.

    When ``activation_dtype`` is supplied, the decode also preserves the
    stored scale values for that activation: an activation wider than the
    scales decodes at its own precision, and a half activation that cannot
    hold every stored scale value exactly promotes to FP32. A range-only
    caller that omits ``activation_dtype`` keeps the historical scale-dtype
    choice.
    """

    if not isinstance(scales, torch.Tensor):
        return (
            activation_dtype
            if activation_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            else torch.float32
        )
    if scales.dtype == torch.float64:
        return torch.float64
    if activation_dtype == torch.float64:
        return torch.float64
    if scales.numel() == 0 or scales.device.type == "meta":
        return minimum_decode_dtype(scales.dtype, activation_dtype, lambda _dtype: True)
    if torch.compiler.is_compiling() or (scales.device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        # A stateless projection may be captured without prepared metadata.
        # Use a conservative dtype without reading a device scalar.
        return torch.float32 if scales.dtype == torch.float16 else torch.float64
    if activation_dtype is not None:
        return decode_dtype_for_activation(scales, scales.dtype, bits, activation_dtype)
    return decode_dtype_for_extremes(scale_magnitude_extremes(scales), scales.dtype, bits)


def awq_linear(x, qweight, qzeros, scales, *, bits, group_size, bias=None, row_tile_size=0, decode_dtype=None):
    """Apply one packed AWQ projection with the checkpoint's scale dtype."""
    if type(bits) is not int or not 2 <= bits <= 8:
        raise ValueError("bits must be an integer between 2 and 8")
    if qweight.ndim != 2 or scales.ndim != 2 or not qweight.numel() or not scales.numel():
        raise ValueError("Expected nonempty 2-D AWQ weights and scales")
    rows, words = qweight.shape
    groups, columns = scales.shape
    group = rows if group_size == -1 else group_size
    if type(group_size) is not int or group <= 0 or groups * group != rows:
        raise ValueError("Scale group count does not match group_size and input width")
    if (bits == 4 and columns % 8) or words != (columns * bits + 31) // 32 or qzeros.shape != (groups, words):
        raise ValueError("Packed AWQ shapes do not match the bit width and scales")
    if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
        raise ValueError("Expected packed int32 AWQ weights and zero points")
    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad or scales.requires_grad or (bias is not None and bias.requires_grad)
    )
    if (
        not x.numel()
        and not needs_grad
        and x.ndim > 0
        and x.shape[-1] == rows
        and x.is_floating_point()
        and x.device == qweight.device == qzeros.device == scales.device
        and (bias is None or (bias.shape == (columns,) and bias.device == x.device))
    ):
        return x.new_empty((*x.shape[:-1], columns))
    if decode_dtype is None:
        decode_dtype = awq_decode_dtype(scales, bits, activation_dtype=x.dtype)
    if x.device.type == "mps" and decode_dtype == torch.float64:
        # MPS has no FP64 arithmetic. A checkpoint that exceeds even the
        # FP32 weight range needs a call-local CPU decode and projection.
        return awq_linear(
            x.cpu(),
            qweight.cpu(),
            qzeros.cpu(),
            scales.cpu(),
            bits=bits,
            group_size=group_size,
            bias=None if bias is None else bias.cpu(),
            decode_dtype=decode_dtype,
        ).to(x.device)
    weight = dequantize_gemm(qweight, qzeros, scales.to(dtype=decode_dtype), bits, group_size)
    if (
        x.device.type == "cuda"
        and torch.version.hip is None
        and x.dtype == weight.dtype
        and x.dtype in (torch.float16, torch.bfloat16)
        and not torch.is_autocast_enabled("cuda")
        and (bias is None or bias.dtype != torch.float64)
    ):
        # CUDA can split the reduction and round each partial sum in the output dtype.
        # The FP32-output operators have no autograd formula, so keep the existing
        # linear path when a caller differentiates through an operand.
        if not needs_grad:
            flat = x.reshape(-1, rows)

            def project(block):
                if bias is None:
                    return torch.mm(block, weight, out_dtype=torch.float32)
                if torch.compiler.is_compiling():
                    return torch.mm(block, weight, out_dtype=torch.float32) + bias.float()
                return torch.addmm(bias.float(), block, weight, out_dtype=torch.float32)

            output = fixed_row_projection(flat, project, row_tile_size)
            return output.to(x.dtype).reshape(*x.shape[:-1], columns)
    return fixed_row_projection(x, partial(linear_with_checkpoint_bias, weight=weight.T, bias=bias), row_tile_size)
