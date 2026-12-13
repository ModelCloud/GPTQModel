# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# AWQ reference: MIT Han Lab, MIT License, https://github.com/mit-han-lab/llm-awq

"""AWQ checkpoint packing and decoding using PyTorch tensors."""

import math
from functools import partial

import torch

from .decode_dtype import decode_dtype_for_extremes, scale_magnitude_extremes
from .nn import fixed_row_projection, linear_with_checkpoint_bias


AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]
AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def _pack_contiguous(values: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack the final dimension as a continuous little-endian bit stream."""
    if bits not in range(2, 9):
        raise ValueError(f"AWQ packing requires 2 through 8 bits, got {bits}")
    count = values.shape[-1]
    blocks = math.ceil(count / 32)
    masked = torch.bitwise_and(values.to(torch.int32), (1 << bits) - 1)
    padded = torch.nn.functional.pad(masked, (0, blocks * 32 - count)) if blocks * 32 != count else masked
    codes = padded.view(*values.shape[:-1], blocks, 32)
    words = torch.empty((*values.shape[:-1], blocks, bits), dtype=torch.int32, device=values.device)

    # Each packed word reads only the source fields that overlap it. Signed
    # INT32 sum is equivalent to OR because those fields share no bits.
    for word in range(bits):
        bit_start = word * 32
        first_code = bit_start // bits
        last_code = math.ceil((bit_start + 32) / bits)
        shifts = torch.arange(first_code, last_code, dtype=torch.int32, device=values.device)
        shifts.mul_(bits).sub_(bit_start)
        fields = codes[..., first_code:last_code]
        shifted = torch.where(shifts < 0, fields >> -shifts.clamp_max(0), fields << shifts.clamp_min(0))
        torch.sum(shifted, dim=-1, dtype=torch.int32, out=words[..., word])
    return words.flatten(-2)[..., :math.ceil(count * bits / 32)].contiguous()


def pack_awq(iweights: torch.Tensor, izeros: torch.Tensor, bits: int):
    """Pack natural AWQ codes while retaining the established INT4 layout."""
    if bits == 4:
        # The classic layout is one int32 per eight codes. Pack it directly
        # instead of materializing the padded int64 bit-stream used by the
        # generic 2..8-bit path.
        if iweights.shape[-1] % 8 != 0 or izeros.shape[-1] % 8 != 0:
            raise ValueError("INT4 AWQ packing requires the packed dimension to be divisible by 8.")
        mask = (1 << bits) - 1
        iweights = torch.bitwise_and(iweights, mask).to(torch.int32)
        izeros = torch.bitwise_and(izeros, mask).to(torch.int32)
        return (
            pack_awq_columns(iweights, bits, order=AWQ_ORDER),
            pack_awq_columns(izeros, bits, order=AWQ_ORDER),
        )
    return _pack_contiguous(iweights, bits), _pack_contiguous(izeros, bits)


def pack_awq_columns(codes: torch.Tensor, bits: int, order=None) -> torch.Tensor:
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
    grouped = codes[..., : columns * pack_num].to(torch.int32) & ((1 << bits) - 1)
    grouped = grouped.reshape(*leading_shape, columns, pack_num)
    if order is not None:
        grouped = grouped[..., order]
    packed = torch.zeros((*leading_shape, columns), dtype=torch.int32, device=codes.device)
    for index in range(pack_num):
        packed |= grouped[..., index] << (index * bits)
    return packed


def awq_affine_codes(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_index: torch.Tensor,
    max_code: int,
    *,
    weight_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Round AWQ codes on the checkpoint scale grid.

    Weight is [out_features, in_features]. Scales and zeros are [out_features,
    groups], with group_index mapping input columns to groups. The returned
    codes have the arithmetic dtype. Callers cast them to their packed dtype.

    Keep the historical operation order for finite quotients. If a quotient
    overflows, use a division-first FP64 expression for those codes.
    """
    scales32 = scales.float()
    offsets = zeros.float() * scales32
    codes = weight.to(weight_dtype) + offsets.index_select(1, group_index)
    codes.div_(scales32.index_select(1, group_index))
    non_finite = ~torch.isfinite(codes)
    codes.round_().clamp_(0, max_code)
    if not non_finite.any():
        return codes

    # Round on the CPU when the device cannot do FP64 arithmetic. Casting a
    # recovered quotient to FP32 before rounding can snap it onto a half-step.
    wide_device = weight.device if weight.device.type in ("cpu", "cuda") else "cpu"
    wide_scales = scales.to(device=wide_device, dtype=torch.float64)
    wide_zeros = zeros.to(device=wide_device, dtype=torch.float64)
    wide_group_index = group_index.to(wide_device)

    # Bound FP64 scratch even when every group overflows.
    tile_columns = max(1, (1 << 20) // weight.shape[0])
    for start in range(0, weight.shape[1], tile_columns):
        columns = slice(start, start + tile_columns)
        recover = non_finite[:, columns]
        if not recover.any():
            continue

        groups = wide_group_index[columns]
        weight64 = weight[:, columns].to(device=wide_device, dtype=torch.float64)
        scales64 = wide_scales.index_select(1, groups)
        zeros64 = wide_zeros.index_select(1, groups)
        finite_inputs = (
            torch.isfinite(weight64)
            & torch.isfinite(scales64)
            & (scales64 != 0)
            & torch.isfinite(zeros64)
        )
        recovered = (weight64 / scales64 + zeros64).round_().clamp_(0, max_code)
        tile = codes[:, columns]
        tile.copy_(torch.where(recover & finite_inputs.to(recover), recovered.to(tile), tile))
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
    blocks = math.ceil(count / 32)
    words = torch.zeros((*qtensor.shape[:-1], blocks * bits), dtype=torch.int64, device=qtensor.device)
    words[..., :qtensor.shape[-1]] = qtensor.to(torch.int64) & 0xFFFFFFFF
    words = words.view(*qtensor.shape[:-1], blocks, bits)
    codes = torch.empty((*qtensor.shape[:-1], blocks, 32), dtype=torch.int64, device=qtensor.device)
    mask = (1 << bits) - 1
    for index in range(32):
        bit = index * bits
        word, shift = divmod(bit, 32)
        value = words[..., word] >> shift
        if shift + bits > 32:
            value |= words[..., word + 1] << (32 - shift)
        codes[..., index] = value & mask
    codes = codes.flatten(-2)[..., :count]
    return codes if dtype is None else codes.to(dtype)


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
        codes = _unpack_columnwise(
            qweight[start:stop], bits, out_features, dtype=torch.int32, shifts=shifts
        )

        if start % group == 0 and (stop - start) % group == 0 and stop <= group_covered_rows:
            tiles = (stop - start) // group
            first_group = start // group
            # `reshape` also accepts the sliced view that a packed word count
            # above `out_features` produces, where `view` would refuse.
            block = codes.reshape(tiles, group, out_features)
            block.sub_(izeros[first_group:first_group + tiles].unsqueeze(1))
            target = weight[start:stop].reshape(tiles, group, out_features)
            if fused_write:
                torch.mul(
                    block, scales[first_group:first_group + tiles].unsqueeze(1), out=target
                )
            else:
                target.copy_(
                    block * scales[first_group:first_group + tiles].unsqueeze(1)
                )
            del block, codes
            continue

        # Partial groups (including groups larger than the tile budget) and
        # rows past the last group broadcast one group row at a time.
        first_group = min(start // group, num_groups - 1)
        last_group = min((stop - 1) // group, num_groups - 1)
        for group_index in range(first_group, last_group + 1):
            group_start = group_index * group
            # The last group also covers a tail of rows that does not fill it.
            group_stop = (
                in_features
                if group_index == num_groups - 1
                else min(group_start + group, in_features)
            )
            lo = max(start, group_start)
            hi = min(stop, group_stop)
            if lo >= hi:
                continue
            block = codes[lo - start:hi - start]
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


def awq_decode_dtype(scales, bits):
    """Choose a range-safe decode without changing the checkpoint tensor."""
    if scales.dtype == torch.float64:
        return torch.float64
    if torch.compiler.is_compiling() or (
        scales.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    ):
        # A stateless projection may be captured without prepared metadata.
        # Use a conservative dtype without reading a device scalar.
        return torch.float32 if scales.dtype == torch.float16 else torch.float64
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
    if decode_dtype is None:
        decode_dtype = awq_decode_dtype(scales, bits)
    if x.device.type == "mps" and decode_dtype == torch.float64:
        # MPS has no FP64 arithmetic. A checkpoint that exceeds even the
        # FP32 weight range needs a call-local CPU decode and projection.
        return awq_linear(
            x.cpu(), qweight.cpu(), qzeros.cpu(), scales.cpu(),
            bits=bits, group_size=group_size, bias=None if bias is None else bias.cpu(),
            decode_dtype=decode_dtype,
        ).to(x.device)
    weight = dequantize_gemm(qweight, qzeros, scales.to(dtype=decode_dtype), bits, group_size)
    if (
        x.device.type == "cuda" and torch.version.hip is None
        and x.dtype == weight.dtype and x.dtype in (torch.float16, torch.bfloat16)
        and not torch.is_autocast_enabled("cuda")
    ):
        # CUDA can split the reduction and round each partial sum in the output dtype.
        # The FP32-output operators have no autograd formula, so keep the existing
        # linear path when a caller differentiates through an operand.
        needs_grad = torch.is_grad_enabled() and (
            x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
        )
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
