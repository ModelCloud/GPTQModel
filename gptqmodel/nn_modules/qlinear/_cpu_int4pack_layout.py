# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Invert the CPU ``aten::_convert_weight_to_int4pack_for_cpu`` permutation.

The CPU int4 kernels hand their checkpoint ``qweight`` to
``aten::_convert_weight_to_int4pack_for_cpu`` and keep the packed result as the
runtime operand. That op is a pure nibble permutation: it reads a
``[rows, columns]`` int32 tile of 4-bit codes and writes ``[rows, columns // 2]``
uint8 bytes, so it can be inverted exactly.

The permutation is selected at *runtime* by PyTorch's CPU capability dispatch
(``vec::Vectorized<float>::size() * 4`` rows per block, plus a lane interleave
for the full AVX2/AVX512 block). A hard-coded layout would corrupt checkpoints
on another host, so :func:`int4pack_block_size` probes the local op once and
:func:`int4pack_to_codes` verifies the round trip before it is used.

Even a probe is only a guess about the shapes a real layer uses, so this module
is never trusted on its own: ``finalize_fused_train_state`` rebuilds a layer's
checkpoint words and compares them bitwise with the clone captured before the
transform. Only an exact match drops that clone; otherwise the clone stays and
is what a save emits. If the probe cannot establish the layout, callers keep
the checkpoint snapshot instead of guessing.
"""

from __future__ import annotations

import functools

import torch

from ...utils.torch import _torch_right_shift
from ._decode_dtype import decode_dtype_for_scales


#: Candidate rows-per-block values. ``64`` is AVX512, ``32`` AVX2, ``16`` the
#: common NEON/VSX width, and ``4``/``8`` the scalar and 256-bit-float widths.
_CANDIDATE_BLOCK_SIZES = (64, 32, 16, 8, 4)

#: Row-tile budget for the dense runtime decode. One tile of decode-dtype
#: scratch stays live beside the output weight, so the full-weight decode no
#: longer keeps several ``[in, out]`` planes alive at once.
_DENSE_DECODE_TILE_BYTES = 8 * 1024 * 1024

#: Budget for the int32 code tile while packing an AWQ checkpoint into the
#: ATen int4pack layout. A full plane is four bytes per weight, so tiling by
#: ATen row blocks keeps the transient code plane proportional to this bound.
_PACK_CODE_TILE_BYTES = 8 * 1024 * 1024

#: Budget for the unpacked uint8 code tile in the dense runtime decode. The
#: decode already bounds the affine product tile; bounding the code plane as
#: well removes the remaining full ``[out, in]`` plane beside the output.
_DENSE_CODE_TILE_BYTES = 2 * 1024 * 1024

#: Budget for the unpacked uint8 code tile while rebuilding checkpoint words.
_REBUILD_CODE_TILE_BYTES = 2 * 1024 * 1024

#: AVX512 AWQ group tiles carry low/high and stack intermediates, so one
#: 4 MiB output group chunk balances the bounded plane against the per-tile
#: column packer overhead.
_REBUILD_AVX512_AWQ_TILE_BYTES = 4 * 1024 * 1024

#: The int4pack AWQ rebuild already runs a column-wise packer per tile; a
#: 4 MiB code tile keeps it within the same latency band as the single-plane
#: inverse while still dropping the full code plane and its lane scratch.
_REBUILD_AWQ_CODE_TILE_BYTES = 4 * 1024 * 1024


def _element_size(dtype: torch.dtype) -> int:
    if dtype in (torch.float16, torch.bfloat16):
        return 2
    if dtype == torch.float32:
        return 4
    if dtype == torch.float64:
        return 8
    return torch.empty((), dtype=dtype).element_size()


def pack_awq_int4_cpu(module) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack AWQ lanes directly into ATen's contiguous [out, in] int32 operand."""
    from gptqmodel_torch.awq import _derive_awq_shifts, _unpack_columnwise

    words = module.qweight.t()
    shifts = _derive_awq_shifts(words.device, module.bits).int()
    in_features = words.size(1)
    out_features = words.size(0) * shifts.numel()
    # AWQ interleaves the output channels in each word. Applying the inverse
    # order in the shifts avoids both a full column gather and a transpose copy.
    block = int4pack_block_size()
    if block is None:
        block = 0
    align = max(16, block)
    tile_rows = max(
        align,
        ((_PACK_CODE_TILE_BYTES // 4) // max(1, in_features) // align) * align,
    )
    if (
        block == 0
        or out_features % shifts.numel() != 0
        or out_features <= align
        or tile_rows >= out_features
    ):
        # Splitting a vector block changes the nibble pairing. Keep the
        # original single call on builds whose layout the probe cannot
        # identify, or when one bounded tile already covers the whole layer.
        codes = torch.empty(
            (words.size(0), shifts.numel(), words.size(1)),
            device=words.device,
            dtype=torch.int32,
        )
        torch.bitwise_right_shift(words[:, None, :], shifts[:, None], out=codes)
        codes.bitwise_and_(15)
        packed = torch.ops.aten._convert_weight_to_int4pack_for_cpu(
            codes.flatten(0, 1), 1
        ).contiguous()
        del codes
        zeros = _unpack_columnwise(
            module.qzeros, module.bits, dtype=torch.int32, shifts=shifts
        )
        return packed, zeros.reshape_as(module.scales).to(torch.uint8)

    # AWQ stores eight output codes per word; rows of the flattened operand
    # are natural output channels. Tile at ATen block boundaries so every tile
    # keeps the same vector-block pairing as one full call.
    packed = torch.empty(
        (out_features, in_features // 2),
        dtype=torch.uint8,
        device=words.device,
    )
    for start in range(0, out_features, tile_rows):
        stop = min(start + tile_rows, out_features)
        word_start = start // shifts.numel()
        word_stop = stop // shifts.numel()
        tile_codes = torch.empty(
            (word_stop - word_start, shifts.numel(), in_features),
            device=words.device,
            dtype=torch.int32,
        )
        torch.bitwise_right_shift(
            words[word_start:word_stop, None, :],
            shifts[:, None],
            out=tile_codes,
        )
        tile_codes.bitwise_and_(15)
        tile = torch.ops.aten._convert_weight_to_int4pack_for_cpu(
            tile_codes.flatten(0, 1), 1
        ).contiguous()
        packed[start:stop].copy_(tile)
        del tile_codes, tile
    zeros = _unpack_columnwise(
        module.qzeros, module.bits, dtype=torch.int32, shifts=shifts
    )
    return packed, zeros.reshape_as(module.scales).to(torch.uint8)


def pack_gptq_int4_cpu(module) -> torch.Tensor:
    """Pack complete ATen output blocks at a time to bound the int32 scratch."""
    words = module.qweight.t()
    shifts = module.wf_unsqueeze_neg_one.flatten()
    order = module._build_ret_idx()
    identity = module._ret_idx_is_identity()
    if not identity:
        word_ids = (order // module.pack_factor).long()
        shifts = shifts[order % module.pack_factor]

    def pack(rows):
        if identity:
            codes = torch.empty((*rows.shape, module.pack_factor), device=words.device, dtype=torch.int32)
            torch.bitwise_right_shift(rows.unsqueeze(-1), shifts, out=codes)
            codes = codes.flatten(1)
        else:
            codes = torch.gather(rows, 1, word_ids.expand(rows.size(0), -1))
            codes.bitwise_right_shift_(shifts)
        codes.bitwise_and_(module.maxq)
        return torch.ops.aten._convert_weight_to_int4pack_for_cpu(codes, 1).contiguous()

    n, k = words.size(0), words.size(1) * module.pack_factor
    budget = 8 * 1024 * 1024
    if n * k * 4 <= budget:
        return pack(words)
    # Splitting a vector block changes the nibble pairing. Keep the original
    # single call on builds whose layout the runtime probe cannot identify.
    block = int4pack_block_size()
    if block is None:
        return pack(words)
    block = max(16, block)  # ATen requires multiples of 16 output channels.
    tile = max(1, budget // (4 * k * block)) * block
    packed = words.new_empty((n, k // 2), dtype=torch.uint8)
    for start in range(0, n, tile):
        packed[start : start + tile].copy_(pack(words[start : start + tile]))
    return packed


def dense_decode_rows_per_tile(out_features: int, dtype: torch.dtype) -> int:
    """Rows per row tile for a bounded dense runtime decode."""

    return max(
        1,
        _DENSE_DECODE_TILE_BYTES // max(1, out_features * _element_size(dtype)),
    )


def _int4pack_op():
    return getattr(torch.ops.aten, "_convert_weight_to_int4pack_for_cpu", None)


def _unpack_blocks(packed: torch.Tensor, block_size: int) -> torch.Tensor:
    """Invert the packer for a known rows-per-block value.

    ``packed`` is the op output ``[rows, columns // 2]`` uint8. The return value
    is ``[rows, columns]`` uint8 of 4-bit codes.
    """

    rows, half = packed.shape
    columns = half * 2
    codes = torch.empty((rows, columns), dtype=torch.uint8, device=packed.device)
    for start in range(0, rows, block_size):
        size = min(block_size, rows - start)
        block = packed[start : start + size]
        lanes = block.reshape(columns, size // 2).t()
        target = codes[start : start + size]
        if block_size in (32, 64) and size == block_size:
            # Full vector blocks pair corresponding rows in the two halves.
            low, high = target[: size // 2], target[size // 2 :]
        else:
            # Partial blocks and non-vectorized builds pair adjacent rows.
            low, high = target[::2], target[1::2]
        low.copy_(lanes).bitwise_and_(0x0F)
        high.copy_(lanes).bitwise_right_shift_(4)
    return codes


def _unpack_blocks_columns(
    packed: torch.Tensor,
    block_size: int,
    col_start: int,
    col_stop: int,
) -> torch.Tensor:
    """Decode only input-code columns ``[col_start, col_stop)``.

    Each ATen block maps its flattened words onto ``[in_features, block//2]``
    before the transpose, so a contiguous range of input columns is a column
    slice of that view. Decoding one input window at a time bounds the uint8
    code plane while callers still write contiguous full output rows.
    """

    rows, half = packed.shape
    in_features = half * 2
    if col_start < 0 or col_stop > in_features or col_start > col_stop:
        raise ValueError(
            f"invalid code-column range [{col_start}, {col_stop}) for "
            f"in_features={in_features}"
        )
    columns = col_stop - col_start
    codes = torch.empty((rows, columns), dtype=torch.uint8, device=packed.device)
    if rows == 0 or columns == 0:
        return codes
    if block_size in (32, 64) and rows % block_size == 0:
        # Batch every full vector block through one view: [blocks, block,
        # half] -> [blocks, in_features, block//2] -> [blocks, block//2, in].
        blocks = rows // block_size
        lanes = (
            packed.reshape(blocks, block_size, half)
            .reshape(blocks, in_features, block_size // 2)
            .transpose(1, 2)
        )
        window = lanes[:, :, col_start:col_stop]
        target = codes.reshape(blocks, block_size, columns)
        low = target[:, : block_size // 2]
        high = target[:, block_size // 2 :]
        low.copy_(window)
        low.bitwise_and_(0x0F)
        high.copy_(window)
        high.bitwise_right_shift_(4)
        return codes

    for start in range(0, rows, block_size):
        size = min(block_size, rows - start)
        block = packed[start : start + size]
        lanes = block.reshape(in_features, size // 2).t()
        window = lanes[:, col_start:col_stop]
        target = codes[start : start + size]
        if block_size in (32, 64) and size == block_size:
            low, high = target[: size // 2], target[size // 2 :]
        else:
            low, high = target[::2], target[1::2]
        low.copy_(window).bitwise_and_(0x0F)
        high.copy_(window).bitwise_right_shift_(4)
    return codes


def _round_trips(block_size: int, rows: int, columns: int) -> bool:
    op = _int4pack_op()
    if op is None:
        return False
    generator = torch.Generator().manual_seed(4395 + rows + columns)
    codes = torch.randint(
        0, 16, (rows, columns), dtype=torch.int32, generator=generator
    )
    packed = op(codes, 1)
    if packed.dtype != torch.uint8:
        return False
    recovered = _unpack_blocks(packed, block_size).to(torch.int32)
    return torch.equal(recovered, codes)


@functools.lru_cache(maxsize=None)
def int4pack_block_size() -> int | None:
    """Return the local packer's rows-per-block, or ``None`` if unknown.

    Two shapes are checked: a full 64-row block distinguishes the vectorized
    layouts, and a 48-row shape exercises the partial-block path. The first
    candidate that round-trips both is the local layout.
    """

    if _int4pack_op() is None:
        return None
    for candidate in _CANDIDATE_BLOCK_SIZES:
        try:
            if _round_trips(candidate, 64, 16) and _round_trips(candidate, 48, 32):
                return candidate
        except Exception:
            continue
    return None


def int4pack_to_codes(
    packed: torch.Tensor, block_size: int | None = None
) -> torch.Tensor:
    """Return the 4-bit codes the CPU int4pack op was given.

    Raises ``RuntimeError`` when the local layout cannot be verified, so a
    caller never rebuilds a checkpoint from an assumed permutation.

    ``block_size`` may carry the value the transform already probed. A traced
    forward passes it explicitly because dynamo would otherwise re-enter the
    probe (and its ``torch.Generator``) inside the graph.
    """

    if not isinstance(packed, torch.Tensor) or packed.dim() != 2:
        raise RuntimeError("CPU int4pack qweight must be a 2D tensor")
    if packed.dtype != torch.uint8:
        raise RuntimeError(
            f"CPU int4pack qweight must be uint8, got {packed.dtype}"
        )
    if block_size is None:
        block_size = int4pack_block_size()
    elif block_size not in _CANDIDATE_BLOCK_SIZES:
        raise RuntimeError(f"unsupported CPU int4pack block size: {block_size}")
    if block_size is None:
        raise RuntimeError("cannot verify the local CPU int4pack layout")
    return _unpack_blocks(packed, block_size)


def _require_packed_codes(
    packed: torch.Tensor, block_size: int | None
) -> int:
    """Validate a live packed operand and its probed block size."""

    if not isinstance(packed, torch.Tensor) or packed.dim() != 2:
        raise RuntimeError("CPU int4pack qweight must be a 2D tensor")
    if packed.dtype != torch.uint8:
        raise RuntimeError(
            f"CPU int4pack qweight must be uint8, got {packed.dtype}"
        )
    if block_size is None:
        raise RuntimeError("cannot verify the local CPU int4pack layout")
    if block_size not in _CANDIDATE_BLOCK_SIZES:
        raise RuntimeError(f"unsupported CPU int4pack block size: {block_size}")
    return block_size


def int4pack_decode_dtype(module, activation_dtype: torch.dtype | None = None) -> torch.dtype:
    """Return a dtype that decodes the module's int4pack operands safely."""

    chooser = getattr(module, "_decode_dtype_for_activation", None)
    if callable(chooser) and activation_dtype is not None:
        return chooser(activation_dtype)
    return decode_dtype_for_scales(
        getattr(module, "scales", None),
        int(getattr(module, "bits", 0)),
        activation_dtype,
    )


def _checkpoint_zero_codes(module) -> torch.Tensor | None:
    """Return the saved checkpoint zero codes when they match ``scales``."""

    if getattr(module, "_fused_operands_shared", False):
        return None
    zero_codes = getattr(module, "_cpu_zero_codes", None)
    scales = getattr(module, "scales", None)
    if not isinstance(zero_codes, torch.Tensor) or not isinstance(scales, torch.Tensor):
        return None
    if tuple(zero_codes.shape) != tuple(scales.shape):
        return None
    return zero_codes


def runtime_int4pack_dense_weight(
    module,
    *,
    use_zero_codes: bool = False,
    activation_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Decode a live CPU int4pack runtime layout to a dense ``[in, out]`` weight.

    The inference transform replaces the checkpoint ``qweight`` with the ATen
    int4pack words and ``qzeros`` with the affine offsets the fused op consumes.
    A grad-requiring call cannot use that op (it runs under ``no_grad``), and a
    traced graph must not restore the checkpoint layout by mutating the module.
    This decodes the runtime operands with the same affine identity instead:

        ``scale * (signed_code - 2**(bits-1)) + zero_offset``

    The result stays in runtime input order; a ``desc_act`` caller must gather
    its activations with ``ret_idx`` before the matmul, exactly as the fused op
    does. Nothing is cached or written back to the module.

    ``use_zero_codes`` decodes from the checkpoint zero codes and the current
    ``scales`` instead of the installed affine ``qzeros``. A traced graph cannot
    run the eager scale-change refresh (#5372) because it reads
    ``tensor_cache_key`` and writes module state, so the compiled grad branch
    asks for this read-only form and sees a scale change immediately (#5571).

    ``activation_dtype`` selects the decode dtype. A half activation decodes
    in the stored scale dtype only while that holds every decoded weight;
    otherwise the operands are converted to FP32 (or FP64) first, exactly as
    the checkpoint-layout AWQ decode does (#5367, #5577).
    """

    bits = int(getattr(module, "bits", 0))
    if bits != 4:
        raise RuntimeError(
            f"{type(module).__name__} cannot decode a {bits}-bit CPU int4pack layout"
        )
    block_size = getattr(module, "_cpu_int4pack_block_size", None)
    if block_size is None:
        raise RuntimeError(
            f"{type(module).__name__} has no verified CPU int4pack block size; "
            "run the first inference forward before a compiled grad forward"
        )
    qweight = getattr(module, "qweight", None)
    scales = getattr(module, "scales", None)
    zeros = getattr(module, "qzeros", None)
    if not all(isinstance(tensor, torch.Tensor) for tensor in (qweight, scales, zeros)):
        raise RuntimeError(
            f"{type(module).__name__} has no live CPU int4pack weight operands"
        )
    decode_dtype = int4pack_decode_dtype(module, activation_dtype)
    zero_codes = _checkpoint_zero_codes(module) if use_zero_codes else None
    if use_zero_codes and zero_codes is None:
        from ._fused_train_state import runtime_zero_offsets_from_codes

        fresh_zeros = runtime_zero_offsets_from_codes(
            module, bits=bits, dtype=decode_dtype
        )
        if fresh_zeros is not None:
            zeros = fresh_zeros

    _require_packed_codes(qweight, block_size)
    out_features = int(qweight.shape[0])
    in_features = int(qweight.shape[1]) * 2
    if scales.dim() != 2 or zeros.dim() != 2:
        raise RuntimeError(
            f"{type(module).__name__} CPU int4pack metadata must be 2D: "
            f"scales={tuple(scales.shape)}, zeros={tuple(zeros.shape)}"
        )
    groups = scales.shape[0]
    if (
        tuple(scales.shape) != (groups, out_features)
        or tuple(zeros.shape) != tuple(scales.shape)
        or groups == 0
        or in_features % groups != 0
    ):
        raise RuntimeError(
            f"{type(module).__name__} CPU int4pack metadata does not match the "
            f"packed weight: codes={(out_features, in_features)}, "
            f"scales={tuple(scales.shape)}, zeros={tuple(zeros.shape)}"
        )

    group_size = in_features // groups
    # The op dequantizes with one scale/offset per input group. Decode one
    # bounded input-column window at a time and broadcast that group's row
    # instead of expanding either the unpacked codes or every group to a full
    # plane. Input windows keep the output rows contiguous.
    weight = torch.empty(
        (in_features, out_features), dtype=decode_dtype, device=qweight.device
    )
    center = 1 << (bits - 1)
    if zero_codes is not None:
        # Match the checkpoint dequantizer's arithmetic so a scale gradient
        # does not pick up affine-offset rounding error.
        grad_operands = (scales,)
    else:
        grad_operands = (scales, zeros)
    track_grad = torch.is_grad_enabled() and any(
        isinstance(tensor, torch.Tensor) and tensor.requires_grad
        for tensor in grad_operands
    )

    rows_per_tile = dense_decode_rows_per_tile(out_features, decode_dtype)
    window_rows = max(
        group_size,
        (
            _DENSE_CODE_TILE_BYTES
            // max(1, out_features)
            // group_size
        )
        * group_size,
    )
    for window_start in range(0, in_features, window_rows):
        window_stop = min(window_start + window_rows, in_features)
        codes = _unpack_blocks_columns(
            qweight, block_size, window_start, window_stop
        )
        for group in range(window_start // group_size, window_stop // group_size):
            group_start = group * group_size
            scale_row = scales[group].to(decode_dtype)
            if zero_codes is not None:
                zero_row = zero_codes[group].to(decode_dtype)
            else:
                zero_row = zeros[group].to(decode_dtype)
            for offset in range(0, group_size, rows_per_tile):
                start = group_start + offset
                stop = group_start + min(offset + rows_per_tile, group_size)
                tile = torch.empty(
                    (stop - start, out_features),
                    dtype=decode_dtype,
                    device=qweight.device,
                )
                tile.copy_(
                    codes[
                        :,
                        start - window_start : stop - window_start,
                    ].t()
                )
                if zero_codes is not None:
                    if track_grad:
                        weight[start:stop] = (tile - zero_row) * scale_row
                    else:
                        tile.sub_(zero_row)
                        tile.mul_(scale_row)
                        weight[start:stop].copy_(tile)
                else:
                    if track_grad:
                        weight[start:stop] = (
                            scale_row * (tile - center) + zero_row
                        )
                    else:
                        tile.sub_(center)
                        tile.mul_(scale_row)
                        tile.add_(zero_row)
                        weight[start:stop].copy_(tile)
                del tile
        del codes
    return weight


def bounded_checkpoint_gptq_weight(
    module,
    *,
    num_itr: int = 1,
    dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Decode a checkpoint-layout GPTQ weight in bounded row chunks.

    ``TorchFusedLinear`` and ``TorchAtenLinear`` call their inherited
    ``dequantize_weight`` for a grad-enabled forward before the fused layout
    is installed (and while training). The base implementation materializes
    the full ``[in_features, out_features]`` code plane, both gathered affine
    planes and the difference/product planes beside the returned weight.
    This decoder keeps the same arithmetic, dtype and autograd behaviour while
    bounding every intermediate to one row chunk. It covers the continuous
    4-bit checkpoint packing those kernels declare and returns ``None`` for any
    layout it does not own so the caller falls back to the base decoder.
    """

    if int(getattr(module, "bits", 0)) != 4 or num_itr < 1:
        return None
    qweight = getattr(module, "qweight", None)
    scales = getattr(module, "scales", None)
    g_idx = getattr(module, "g_idx", None)
    if not all(isinstance(tensor, torch.Tensor) for tensor in (qweight, scales, g_idx)):
        return None
    if qweight.dim() != 2 or scales.dim() != 2 or g_idx.dim() != 1:
        return None
    if qweight.device.type == "meta" or qweight.numel() == 0:
        return None
    pack_factor = int(getattr(module, "pack_factor", 0))
    wf_neg_one = getattr(module, "wf_unsqueeze_neg_one", None)
    dequant_dtype = getattr(module, "dequant_dtype", None)
    maxq = getattr(module, "maxq", None)
    if (
        pack_factor <= 0
        or not isinstance(wf_neg_one, torch.Tensor)
        or dequant_dtype is None
        or maxq is None
    ):
        return None
    if dtype is None:
        dtype = decode_dtype_for_scales(scales, module.bits)

    total_rows = int(qweight.shape[0]) * pack_factor
    total_cols = int(qweight.shape[1])
    available_rows = min(total_rows, int(getattr(module, "in_features", total_rows)))
    g_len = int(g_idx.shape[0])
    if num_itr == 1:
        if g_len != available_rows:
            return None
        out_rows = available_rows
        iterations = [(0, out_rows, 0, total_cols)]
    else:
        if g_len % num_itr != 0:
            return None
        out_rows = g_len // num_itr
        if out_rows == 0 or out_rows * num_itr > available_rows:
            return None
        out_dim = total_cols // num_itr
        iterations = []
        for index in range(num_itr):
            src_start = index * out_rows
            src_stop = src_start + out_rows
            col_start = index * out_dim
            col_stop = total_cols if index == num_itr - 1 else (index + 1) * out_dim
            iterations.append((src_start, src_stop, col_start, col_stop))

    zeros = module.unpack_zero_points()
    wide = dtype != scales.dtype
    scales_work = scales.to(dtype) if wide else scales
    zeros_work = zeros.to(dtype) if wide else zeros
    g_idx_long = g_idx.to(torch.int64) if g_idx.dtype != torch.int64 else g_idx
    requires_grad = torch.is_grad_enabled() and any(
        tensor.requires_grad for tensor in (qweight, scales, zeros)
    )

    dtype_bytes = _element_size(dtype)
    # One unpacked-code byte plus at most two dtype-sized affine/product planes
    # stay live per chunk. Autograd keeps an extra product plane per chunk.
    scratch_per_element = 1 + (3 if requires_grad else 2) * dtype_bytes
    out = torch.empty((out_rows, total_cols), dtype=dtype, device=qweight.device)

    for src_start, src_stop, col_start, col_stop in iterations:
        cols = col_stop - col_start
        rows_per_tile = max(
            1, _DENSE_DECODE_TILE_BYTES // max(1, cols * scratch_per_element)
        )
        rows_per_tile = max(
            pack_factor, (rows_per_tile // pack_factor) * pack_factor
        )
        zeros_iter = zeros_work[:, col_start:col_stop]
        scales_iter = scales_work[:, col_start:col_stop]
        for start in range(src_start, src_stop, rows_per_tile):
            stop = min(start + rows_per_tile, src_stop)
            first_word = start // pack_factor
            last_word = (stop + pack_factor - 1) // pack_factor
            codes = torch.bitwise_and(
                _torch_right_shift(
                    qweight[first_word:last_word, col_start:col_stop]
                    .unsqueeze(1)
                    .expand(-1, pack_factor, -1),
                    wf_neg_one,
                ).to(dequant_dtype),
                maxq,
            ).reshape(-1, cols)
            skip = start - first_word * pack_factor
            codes = codes[skip : skip + (stop - start)]
            group = g_idx_long[start:stop]
            if wide:
                value = codes.to(dtype)
                del codes
                if requires_grad:
                    value = value - zeros_iter.index_select(0, group)
                    value = value * scales_iter.index_select(0, group)
                else:
                    value.sub_(zeros_iter.index_select(0, group))
                    value.mul_(scales_iter.index_select(0, group))
            else:
                diff = codes - zeros_iter.index_select(0, group)
                del codes
                if requires_grad:
                    value = scales_iter.index_select(0, group) * diff
                else:
                    value = diff.to(dtype)
                    del diff
                    value.mul_(scales_iter.index_select(0, group))
            row_start = start - src_start
            out[row_start : row_start + (stop - start), col_start:col_stop].copy_(
                value
            )
            del value
    return out


def rebuild_gptq_qweight(module) -> torch.Tensor:
    """Rebuild the GPTQ checkpoint ``qweight`` from the live int4pack words.

    The result is ``int32`` in the checkpoint's ``[in_features // pack_factor,
    out_features]`` layout; ``finalize_fused_train_state`` verifies it against
    the pre-transform bytes before the duplicate is dropped.

    A ``desc_act`` checkpoint reorders the input rows by ``ret_idx`` before
    packing (``weight.index_select(0, ret_idx)``), so the packed codes are in
    *group* order. ``ret_idx`` is a permutation of ``[0, in_features)`` and the
    module keeps it, so scattering the codes back with ``index_copy_`` is the
    exact inverse (#5013).
    """

    packed = module.qweight
    out_features, half = packed.shape
    in_features = half * 2
    ret_idx = None
    identity = getattr(module, "_ret_idx_is_identity", None)
    # Meta moves rebuild only the shape and cannot decide the permutation.
    if callable(identity) and not packed.is_meta and not identity():
        ret_idx = module._build_ret_idx().to(device=packed.device, dtype=torch.long)
        if ret_idx.numel() != in_features:
            raise RuntimeError(
                "CPU int4pack ret_idx does not describe the packed input rows"
            )

    # Start on whole int4pack blocks for every supported CPU layout. Bound
    # each byte code plane to 2 MiB or one block for very wide projections.
    align = max(_CANDIDATE_BLOCK_SIZES)
    tile_rows = align * max(1, (2 << 20) // (align * max(1, in_features)))
    pack_factor = module.pack_factor
    words = packed.new_zeros((in_features // pack_factor, out_features), dtype=torch.int32)
    for start in range(0, out_features, tile_rows):
        stop = min(start + tile_rows, out_features)
        codes = int4pack_to_codes(packed[start:stop])
        if ret_idx is not None:
            codes = torch.empty_like(codes).index_copy_(1, ret_idx, codes)
        grouped = codes.t().reshape(-1, pack_factor, stop - start)
        target = words[:, start:stop]
        for index in range(pack_factor):
            lane = grouped[:, index, :].to(torch.int32)
            target.bitwise_or_(lane.bitwise_left_shift_(index * module.bits))
            del lane
        del grouped, codes
    return words


def rebuild_avx512_awq_qweight(module) -> torch.Tensor:
    """Rebuild an AWQ checkpoint ``qweight`` from the AVX512-BF16 runtime words.

    ``TorchCpuAvx512AwqLinear.transform_cpu`` hands the checkpoint words to the
    extension's ``pack_awq_int4``, which is a pure nibble permutation: it reads
    the AWQ-interleaved checkpoint words and writes ``uint8 [out_features,
    in_features // 2]`` where each byte pairs output column ``group * 32 + row``
    (low nibble) with ``group * 32 + row + 16`` (high nibble) for one input
    feature. Undoing it only needs the reverse read plus the same
    ``pack_awq_columns(..., order=AWQ_ORDER)`` interleave the quantizer used, so
    this path is pure Torch and does not need the extension or AVX512-BF16
    (#5013).

    The result is verified bitwise against the pre-transform clone by
    ``finalize_fused_train_state`` before that clone is dropped, so an
    unexpected layout keeps the snapshot instead of exporting garbage.
    """

    from ...quantization.awq.utils.packing_utils import AWQ_ORDER, pack_awq_columns

    packed = module.qweight
    out_features = int(module.out_features)
    in_features = int(module.in_features)
    if (
        not isinstance(packed, torch.Tensor)
        or packed.dtype != torch.uint8
        or packed.dim() != 2
    ):
        raise RuntimeError(
            "AVX512 AWQ qweight must be a 2D uint8 tensor of packed nibbles"
        )
    if out_features % 32 != 0 or in_features % 2 != 0:
        raise RuntimeError(
            "AVX512 AWQ qweight requires out_features % 32 == 0 and an even "
            f"in_features, got out={out_features} in={in_features}"
        )
    groups = out_features // 32
    k_half = in_features // 2
    if tuple(packed.shape) != (out_features, k_half):
        raise RuntimeError(
            "AVX512 AWQ qweight shape "
            f"{tuple(packed.shape)} does not match {(out_features, k_half)}"
        )
    # ``pack_awq_int4`` writes, per (group, input-feature-pair, output-row):
    #   byte = code(low_col) | code(high_col) << 4
    # at ``group * k_half * 32 + (k // 2) * 32 + row * 2 + (k % 2)``, where
    # ``low_col = group * 32 + row`` and ``high_col = low_col + 16``.
    # Each group of 32 output columns is independent in the packed layout.
    # Decode a bounded group tile into codes, pack it, and copy its words into
    # the preallocated checkpoint tensor instead of holding a full uint8 code
    # plane and its low/high permutations beside the result.
    all_blocks = packed.reshape(groups, k_half, 16, 2)
    pack_factor = 32 // int(module.bits)
    tile_groups = max(
        1, _REBUILD_AVX512_AWQ_TILE_BYTES // max(1, in_features * 32)
    )
    result = torch.empty(
        (in_features, out_features // pack_factor),
        dtype=torch.int32,
        device=packed.device,
    )
    for group_start in range(0, groups, tile_groups):
        group_stop = min(group_start + tile_groups, groups)
        blocks = all_blocks[group_start:group_stop]
        low = (blocks & 0x0F).permute(1, 3, 0, 2)  # [k_half, pair, group, row]
        high = torch.bitwise_right_shift(blocks, 4).permute(1, 3, 0, 2)
        tile_groups_here = group_stop - group_start
        codes = torch.empty(
            (k_half, 2, tile_groups_here, 2, 16),
            dtype=torch.uint8,
            device=packed.device,
        )
        codes[:, :, :, 0, :] = low
        codes[:, :, :, 1, :] = high
        del low, high  # The packer widens one lane at a time from byte codes.
        codes = codes.reshape(in_features, tile_groups_here * 32)
        word_start = group_start * 32 // pack_factor
        word_stop = group_stop * 32 // pack_factor
        pack_awq_columns(
            codes,
            int(module.bits),
            order=AWQ_ORDER,
            out=result[:, word_start:word_stop],
        )
        del codes
    return result


def avx512_checkpoint_byte_index(module) -> torch.Tensor | None:
    """Byte permutation that restores the checkpoint channel order, or ``None``.

    ``ret_idx`` maps runtime input channels to checkpoint channels. When every
    runtime pair ``(2k, 2k + 1)`` stays adjacent - true for the group-sorted
    ``g_idx`` the CPU packer consumes - the reorder can run on the checkpoint
    *bytes*, half the size of the unpacked codes. Any other permutation returns
    ``None`` so the caller uses the code-level path.
    """

    in_features = module.in_features
    ret_idx = module._build_ret_idx()
    if ret_idx.numel() != in_features:
        return None
    starts = ret_idx[0::2]
    if not torch.equal(ret_idx[1::2], starts + 1):
        return None
    if not bool(torch.all(starts % 2 == 0)):
        return None
    return (starts // 2).to(torch.long)


def _checkpoint_bytes_from_codes(
    codes: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    """Pack ``[out, in]`` 4-bit codes into checkpoint bytes ``[out, in // 2]``."""

    pairs = codes.reshape(out_features, in_features // 2, 2)
    return torch.bitwise_or(
        pairs[..., 0],
        torch.bitwise_left_shift(pairs[..., 1], 4),
    )


def _checkpoint_words(
    checkpoint_bytes: torch.Tensor, out_features: int, in_features: int
) -> torch.Tensor:
    """View checkpoint bytes as ``[in // 8, out]`` little-endian int32 words."""

    words_per_row = in_features // 8
    words = (
        checkpoint_bytes.reshape(out_features, words_per_row, 4)
        .permute(1, 0, 2)
        .contiguous()
    )
    return words.view(torch.int32).reshape(words_per_row, out_features)


def rebuild_avx512_qweight(module) -> torch.Tensor:
    """Rebuild the GPTQ checkpoint ``qweight`` from the AVX512 runtime words.

    ``TorchCpuAvx512Linear.transform_cpu`` sorts the input channels by GPTQ
    group (``ret_idx``) and packs with ``pack_hf_int4``. The checkpoint keeps
    the original channel order, so the inverse restores that order and packs
    the nibbles back into ``[in_features // pack_factor, out_features]``.

    ``unpack_hf_int4`` is the documented inverse of ``pack_hf_int4``, so this
    path is pure Torch and works without the ATen int4pack ops. The result is
    verified against the pre-transform bytes by
    ``finalize_fused_train_state`` before the duplicate is dropped.

    The checkpoint bytes are built in one pass over the packed tensor and four
    of them are viewed as one little-endian ``int32`` word, replacing the old
    ``codes.t().reshape(...)`` plus eight strided shift/OR passes (issue
    #4884). A ``desc_act`` channel order is applied at the byte level when it
    keeps input pairs adjacent and at the code level otherwise; both emit the
    same bytes.
    """

    from .torch_cpu_avx512 import avx512_checkpoint_bytes, unpack_hf_int4

    out_features = module.out_features
    in_features = module.in_features
    identity = module._ret_idx_is_identity()
    byte_index = None if identity else avx512_checkpoint_byte_index(module)
    split_ret_idx = None
    if not identity and byte_index is None:
        # Split pairs require a code scatter. Avoid building checkpoint bytes
        # in runtime order because the scatter would immediately replace them.
        split_ret_idx = module._build_ret_idx().to(
            device=module.qweight.device, dtype=torch.long
        )

    # Bound the checkpoint byte plane and code scatter to a tile of output
    # channels. The packed AVX512 layout groups output rows by 32, so a tile
    # at that boundary unpacks and scatters exactly the same bytes.
    tile_rows = max(
        32,
        (
            _REBUILD_CODE_TILE_BYTES
            // max(1, in_features // 2)
            // 32
        )
        * 32,
    )
    words = torch.empty(
        (in_features // 8, out_features),
        dtype=torch.int32,
        device=module.qweight.device,
    )
    for out_start in range(0, out_features, tile_rows):
        out_stop = min(out_start + tile_rows, out_features)
        tile_out = out_stop - out_start
        if split_ret_idx is not None:
            codes = unpack_hf_int4(
                module.qweight[out_start:out_stop],
                out_features=tile_out,
                in_features=in_features,
            )
            restored = torch.empty_like(codes)
            restored.index_copy_(1, split_ret_idx, codes)
            del codes
            checkpoint_bytes = _checkpoint_bytes_from_codes(
                restored, tile_out, in_features
            )
            del restored
        else:
            checkpoint_bytes = avx512_checkpoint_bytes(
                module.qweight[out_start:out_stop],
                out_features=tile_out,
                in_features=in_features,
            )
            if byte_index is not None:
                restored_bytes = torch.empty_like(checkpoint_bytes)
                restored_bytes.index_copy_(1, byte_index, checkpoint_bytes)
                checkpoint_bytes = restored_bytes
        words[:, out_start:out_stop].copy_(
            _checkpoint_words(checkpoint_bytes, tile_out, in_features)
        )
        del checkpoint_bytes
    return words


def rebuild_awq_qweight(module) -> torch.Tensor:
    """Rebuild the AWQ checkpoint ``qweight`` from the live int4pack words.

    The transform extracts nibbles in natural column order, so the inverse
    re-applies the AWQ column order and packs the words back.
    """

    from ...quantization.awq.utils.packing_utils import AWQ_ORDER, pack_awq_columns

    packed = module.qweight
    block_size = getattr(module, "_cpu_int4pack_block_size", None)
    if block_size is None:
        codes = int4pack_to_codes(packed)  # [out_features, in_features]
        return pack_awq_columns(codes.t(), module.bits, order=AWQ_ORDER)
    _require_packed_codes(packed, block_size)
    out_features, half = packed.shape
    in_features = half * 2
    pack_factor = 32 // int(module.bits)
    if out_features % pack_factor != 0:
        codes = int4pack_to_codes(packed, block_size=block_size)
        return pack_awq_columns(codes.t(), module.bits, order=AWQ_ORDER)
    result = torch.empty(
        (in_features, out_features // pack_factor),
        dtype=torch.int32,
        device=packed.device,
    )
    align = max(pack_factor, block_size)
    tile_rows = max(
        align,
        (_REBUILD_AWQ_CODE_TILE_BYTES // max(1, in_features) // align) * align,
    )
    for start in range(0, out_features, tile_rows):
        stop = min(start + tile_rows, out_features)
        codes = _unpack_blocks(packed[start:stop], block_size)
        pack_awq_columns(
            codes.t(),
            module.bits,
            order=AWQ_ORDER,
            out=result[:, start // pack_factor : stop // pack_factor],
        )
        del codes
    return result


__all__ = [
    "dense_decode_rows_per_tile",
    "int4pack_block_size",
    "int4pack_to_codes",
    "rebuild_avx512_awq_qweight",
    "rebuild_avx512_qweight",
    "rebuild_awq_qweight",
    "rebuild_gptq_qweight",
    "runtime_int4pack_dense_weight",
]
