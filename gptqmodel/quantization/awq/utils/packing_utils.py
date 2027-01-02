# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# AWQ reference: MIT Han Lab, MIT License, https://github.com/mit-han-lab/llm-awq

import math
import threading

import torch

from gptqmodel_torch.awq import (
    _AWQ_DEQUANT_TILE_BYTES,
    AWQ_REVERSE_ORDER,
    _derive_awq_shifts,
    _pack_contiguous,
)
from gptqmodel_torch.awq import (
    AWQ_ORDER as AWQ_ORDER,
)
from gptqmodel_torch.awq import (
    _unpack_columnwise as _unpack_columnwise,
)
from gptqmodel_torch.awq import (
    dequantize_gemm as _decode_awq,
)
from gptqmodel_torch.awq import (
    pack_awq as pack_awq,
)
from gptqmodel_torch.awq import (
    pack_awq_columns as pack_awq_columns,
)
from gptqmodel_torch.awq import (
    reverse_awq_order as reverse_awq_order,
)
from gptqmodel_torch.awq import (
    unpack_awq as unpack_awq,
)
from gptqmodel_torch.layout import is_transformers_conv1d

from ....utils.torch import dynamo_is_compiling


def source_weight_out_in(linear: torch.nn.Module) -> torch.Tensor:
    """Return ``linear``'s weight in the Linear ``[out_features, in_features]`` layout.

    ``transformers.Conv1D`` (GPT-2 and friends) stores ``[in_features,
    out_features]``. AWQ pads and groups along the input-channel axis, so every
    AWQ packer must transpose a Conv1D before packing, exactly like the GPTQ
    packer does (#4887). A Linear weight is returned unchanged.
    """

    weight = linear.weight.detach()
    if is_transformers_conv1d(linear):
        weight = weight.t()
    return weight


_AWQ_PACK_TILE_BYTES = 4 * 1024 * 1024
_AWQ_REPACK_TILE_BYTES = 16 * 1024 * 1024


def _pack_exllama_4bit_weight(iweights: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Pack eight input rows per word, tiled over bounded group rows."""
    groups = iweights.shape[0] // 8
    view = iweights.view(groups, 8, -1)
    cols = view.shape[2]
    if out is None:
        out = torch.empty((groups, cols), dtype=torch.int32, device=iweights.device)
    if groups == 0 or cols == 0:
        return out
    tile_groups = max(1, _AWQ_PACK_TILE_BYTES // max(cols * 4, 1))
    if tile_groups >= groups:
        tile_groups = groups
    for start in range(0, groups, tile_groups):
        stop = min(start + tile_groups, groups)
        chunk = view[start:stop]
        target = out[start:stop]
        if iweights.dtype == torch.int32:
            target.copy_(chunk[:, 0, :])
            for lane in range(1, 8):
                shifted = torch.bitwise_left_shift(chunk[:, lane, :], lane * 4)
                target.add_(shifted)
                del shifted
        else:
            target.zero_()
            for lane in range(8):
                shifted = chunk[:, lane, :].to(dtype=torch.int32, copy=True)
                shifted.bitwise_left_shift_(lane * 4)
                target.add_(shifted)
                del shifted
    return out


def _pack_exllama_4bit_zeros(izeros: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Pack eight zero-point columns per word in bounded row chunks."""
    view = izeros.view(-1, izeros.shape[1] // 8, 8)
    groups, words, _ = view.shape
    if out is None:
        out = torch.empty((groups, words), dtype=torch.int32, device=izeros.device)
    if groups == 0 or words == 0:
        return out
    tile_groups = max(1, _AWQ_PACK_TILE_BYTES // max(words * 4, 1))
    if tile_groups >= groups:
        tile_groups = groups
    for start in range(0, groups, tile_groups):
        stop = min(start + tile_groups, groups)
        chunk = view[start:stop]
        target = out[start:stop]
        if izeros.dtype == torch.int32:
            target.copy_(chunk[:, :, 0])
            for lane in range(1, 8):
                shifted = torch.bitwise_left_shift(chunk[:, :, lane], lane * 4)
                target.add_(shifted)
                del shifted
        else:
            target.zero_()
            for lane in range(8):
                shifted = chunk[:, :, lane].to(dtype=torch.int32, copy=True)
                shifted.bitwise_left_shift_(lane * 4)
                target.add_(shifted)
                del shifted
    return out


def _pack_exllama_grouped_weight(iweights: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack codes along the input axis when ``bits`` divides 32."""
    rows, cols = iweights.shape
    pack_num = 32 // bits
    groups = math.ceil(rows / pack_num)
    out = torch.empty((groups, cols), dtype=torch.int32, device=iweights.device)
    if rows == 0 or cols == 0:
        return out
    mask = (1 << bits) - 1
    full_groups = rows // pack_num
    if full_groups:
        tile_groups = max(1, _AWQ_PACK_TILE_BYTES // max(cols * 4, 1))
        if tile_groups > full_groups:
            tile_groups = full_groups
        view = iweights[: full_groups * pack_num].view(full_groups, pack_num, cols)
        for start in range(0, full_groups, tile_groups):
            stop = min(start + tile_groups, full_groups)
            chunk = view[start:stop]
            target = out[start:stop]
            if iweights.dtype == torch.int32:
                fields = torch.bitwise_and(chunk[:, 0, :], mask)
                target.copy_(fields)
                del fields
                for lane in range(1, pack_num):
                    fields = torch.bitwise_and(chunk[:, lane, :], mask)
                    fields.bitwise_left_shift_(lane * bits)
                    target.bitwise_or_(fields)
                    del fields
            else:
                target.zero_()
                for lane in range(pack_num):
                    fields = chunk[:, lane, :].to(dtype=torch.int32, copy=True)
                    fields.bitwise_and_(mask)
                    if lane:
                        fields.bitwise_left_shift_(lane * bits)
                    target.bitwise_or_(fields)
                    del fields
    if full_groups < groups:
        tail = iweights[full_groups * pack_num :]
        last = out[full_groups]
        last.zero_()
        for lane in range(tail.shape[0]):
            fields = tail[lane].to(dtype=torch.int32, copy=True)
            fields.bitwise_and_(mask)
            if lane:
                fields.bitwise_left_shift_(bits * lane)
            last.bitwise_or_(fields)
            del fields
    return out


def _repack_divisible_weight(qweight: torch.Tensor, bits: int) -> torch.Tensor:
    """Transpose a packed AWQ matrix directly when ``bits`` divides 32.

    Each input word holds ``32 // bits`` codes along the output columns.  The
    output word holds the same number of codes along the input rows.  Reading
    one row lane at a time builds the transposed words without materializing a
    full INT32 code plane.
    """
    rows, words = qweight.shape
    pack_num = 32 // bits
    cols = words * pack_num
    groups = math.ceil(rows / pack_num)
    out = torch.empty((groups, cols), dtype=torch.int32, device=qweight.device)
    if groups == 0 or cols == 0:
        return out
    if bits == 4:
        shifts = _derive_awq_shifts(qweight.device, bits).to(torch.int32)
    else:
        shifts = torch.arange(pack_num, dtype=torch.int32, device=qweight.device) * bits
    mask = (1 << bits) - 1
    out_view = out.view(groups, words, pack_num)
    full_groups = rows // pack_num
    if full_groups:
        in_view = qweight[: full_groups * pack_num].view(full_groups, pack_num, words)
        # Each lane expands to one INT32 per output column. Finish all
        # lanes of a tile before moving on to keep the output hot in cache.
        # Keep the same number of passes but distribute full groups evenly.
        # A short final pass would otherwise leave earlier scratch tiles larger.
        max_groups = max(1, _AWQ_REPACK_TILE_BYTES // (cols * 4))
        passes = (full_groups + max_groups - 1) // max_groups
        tile_groups = (full_groups + passes - 1) // passes
        for start in range(0, full_groups, tile_groups):
            stop = min(start + tile_groups, full_groups)
            chunk = in_view[start:stop]
            target = out_view[start:stop]
            for lane in range(pack_num):
                codes = torch.bitwise_right_shift(chunk[:, lane, :].unsqueeze(-1), shifts)
                codes.bitwise_and_(mask)
                if lane:
                    codes.bitwise_left_shift_(lane * bits)
                    target.bitwise_or_(codes)
                else:
                    target.copy_(codes)
                del codes
    if full_groups < groups:
        tail = qweight[full_groups * pack_num :]
        last = out_view[full_groups]
        last.zero_()
        for lane in range(tail.shape[0]):
            codes = torch.bitwise_right_shift(tail[lane].unsqueeze(-1), shifts)
            codes.bitwise_and_(mask)
            if lane:
                codes.bitwise_left_shift_(lane * bits)
            last.bitwise_or_(codes)
            del codes
    return out


def _unpack_awq_codes_chunk(qtensor: torch.Tensor, bits: int) -> torch.Tensor:
    """Unpack one bounded row chunk of a continuous AWQ bit stream."""
    rows, words = qtensor.shape
    cols = words * 32 // bits
    if rows == 0 or cols == 0:
        return torch.empty((rows, cols), dtype=torch.int32, device=qtensor.device)
    blocks = math.ceil(cols / 32)
    padded_words = blocks * bits
    words_buf = torch.zeros((rows, padded_words), dtype=torch.int32, device=qtensor.device)
    words_buf[:, :words].copy_(qtensor)
    view = words_buf.view(rows, blocks, bits)
    positions = torch.arange(32, dtype=torch.int64, device=qtensor.device)
    code_bits = positions * bits
    word_idx = torch.div(code_bits, 32, rounding_mode="floor")
    shifts = (code_bits % 32).to(torch.int32)
    codes = view[..., word_idx]
    codes.bitwise_right_shift_(shifts)
    mask = (1 << bits) - 1
    cross = [
        (position, (position * bits) % 32, (position * bits) // 32 + 1)
        for position in range(32)
        if (position * bits) % 32 + bits > 32
    ]
    for position, shift, next_word in cross:
        add = torch.bitwise_left_shift(view[..., next_word], 32 - shift)
        codes[..., position].bitwise_and_((1 << (32 - shift)) - 1)
        codes[..., position].bitwise_or_(add)
        del add
    codes.bitwise_and_(mask)
    return codes.flatten(-2)[..., :cols]


def _repack_generic_weight(qweight: torch.Tensor, bits: int) -> torch.Tensor:
    """Transpose non-divisor bit widths in bounded row chunks."""
    rows, words = qweight.shape
    cols = words * 32 // bits
    out_words = math.ceil(rows * bits / 32)
    out = torch.empty((out_words, cols), dtype=torch.int32, device=qweight.device)
    if rows == 0 or cols == 0:
        return out
    blocks = math.ceil(cols / 32)
    padded_words = blocks * bits
    bytes_per_row = (cols + padded_words + math.ceil(cols * bits / 32)) * 4
    tile_rows = (_AWQ_REPACK_TILE_BYTES // max(bytes_per_row, 1)) // 32 * 32
    if tile_rows < 32:
        tile_rows = 32
    if tile_rows > rows:
        tile_rows = rows
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        codes = _unpack_awq_codes_chunk(qweight[start:stop], bits)
        packed = _pack_contiguous(codes.T, bits)
        word_start = start * bits // 32
        out[word_start : word_start + packed.shape[-1]].copy_(packed.T)
        del codes, packed
    return out


def _repack_awq4_zeros(qzeros: torch.Tensor) -> torch.Tensor:
    """Restore natural column order for INT4 zero points in bounded scratch."""
    rows, words = qzeros.shape
    out = torch.empty((rows, words), dtype=torch.int32, device=qzeros.device)
    if rows == 0 or words == 0:
        return out
    shifts = _derive_awq_shifts(qzeros.device, 4).to(torch.int32)
    for lane in range(8):
        codes = torch.bitwise_right_shift(qzeros, shifts[lane])
        codes.bitwise_and_(15)
        if lane:
            codes.bitwise_left_shift_(lane * 4)
            out.bitwise_or_(codes)
        else:
            out.copy_(codes)
        del codes
    return out


def _repack_contiguous_zeros(qzeros: torch.Tensor, bits: int) -> torch.Tensor:
    """Copy continuous AWQ zero points, clearing any trailing padding bits."""
    rows, words = qzeros.shape
    out = qzeros.to(dtype=torch.int32, memory_format=torch.contiguous_format, copy=True)
    if rows == 0 or words == 0:
        return out
    cols = words * 32 // bits
    valid_bits = cols * bits - (words - 1) * 32
    if 0 < valid_bits < 32:
        out[..., -1].bitwise_and_((1 << valid_bits) - 1)
    return out


def pack_exllama(iweights: torch.Tensor, izeros: torch.Tensor, bits: int):
    if bits == 4:
        shifts = torch.arange(0, 32, bits, device=iweights.device)
        rows, cols = iweights.shape
        full_rows = rows // 8 * 8
        if rows == 0 or cols == 0:
            qweight = iweights.new_empty((math.ceil(rows / 8), cols), dtype=torch.int32)
        elif iweights.device.type == "npu":
            if rows != full_rows:
                iweights = torch.nn.functional.pad(iweights, (0, 0, 0, 8 - rows % 8))
            iweights = iweights.view(iweights.shape[0] // 8, 8, cols)
            powers = torch.pow(torch.full_like(shifts, 2, dtype=torch.int64), shifts.to(torch.int64))
            qweight = (iweights.to(torch.int64) * powers[None, :, None]).sum(dim=1).to(torch.int32)
        else:
            # Pack one lane at a time in INT32, in bounded group-row chunks.
            # The modulo-2^32 sum matches the previous INT64 sum narrowed to
            # INT32, while avoiding a full-width shifted copy of every code.
            qweight = iweights.new_empty((math.ceil(rows / 8), cols), dtype=torch.int32)
            if full_rows:
                _pack_exllama_4bit_weight(iweights[:full_rows], qweight[:full_rows // 8])
            if rows != full_rows:
                # Pad only the last word to keep scratch independent of K.
                tail = torch.nn.functional.pad(iweights[full_rows:], (0, 0, 0, 8 - rows % 8))
                _pack_exllama_4bit_weight(tail, qweight[-1:])
        if izeros.device.type == "npu":
            izeros = izeros.view(-1, izeros.shape[1] // 8, 8)
            powers = torch.pow(torch.full_like(shifts, 2, dtype=torch.int64), shifts.to(torch.int64))
            qzeros = (izeros.to(torch.int64) * powers[None, None, :]).sum(dim=-1).to(torch.int32)
        else:
            qzeros = _pack_exllama_4bit_zeros(izeros)
        return qweight, qzeros
    if bits in (2, 8):
        return _pack_exllama_grouped_weight(iweights, bits), _pack_contiguous(izeros, bits)
    # GPTQ/ExLlama packs the input axis of qweight and the output axis of
    # qzeros. Transposing lets the same continuous stream helper cover both.
    return _pack_contiguous(iweights.T, bits).T.contiguous(), _pack_contiguous(izeros, bits)


def unpack_reorder_pack(qweight, qzeros, bits):
    if bits in (2, 4, 8):
        qweight_out = _repack_divisible_weight(qweight, bits)
    else:
        qweight_out = _repack_generic_weight(qweight, bits)
    if qzeros is None:
        qzeros_out = None
    elif bits == 4:
        qzeros_out = _repack_awq4_zeros(qzeros)
    else:
        qzeros_out = _repack_contiguous_zeros(qzeros, bits)
    return qweight_out, qzeros_out


# Extraction offsets for a four-bit decode, in AWQ reverse lane order. The
# table is derived with device-side arithmetic because a host-to-device copy is
# rejected inside a CUDA-graph capture and must not run on every portable AWQ
# forward (#4914). Keep one buffer per device.
#
# Two rules govern publication:
#
# * A capture records device work instead of running it, so a table first built
#   inside `torch.cuda.graph(...)` holds uninitialized memory until the graph
#   is replayed. Publishing it would make every later eager dequant decode with
#   those zeros after an abandoned capture (#5094). A capture therefore gets an
#   uncached tensor and only an eager call publishes.
# * Device arithmetic is only *enqueued* on the caller's current stream.
#   Publishing it before that work runs let another stream's lock-free cache
#   hit launch `dequantize_gemm` with uninitialized offsets (#5191). An eager
#   miss therefore copies a tiny pinned host table with a blocking copy: when
#   the copy returns, the published values are complete in device memory and
#   valid on every stream. That is one 64-byte copy once per process and
#   device, cheaper than creating and synchronizing a private stream for the
#   same barrier; the warm path is unchanged.
_AWQ_SHIFTS_CACHE = {}
_AWQ_SHIFTS_LOCK = threading.Lock()


def _is_current_stream_capturing(device: torch.device) -> bool:
    """Whether a CUDA/ROCm graph capture is recording on this stream."""

    # ROCm also reports its device as ``cuda`` and exposes the same API.
    if device.type != "cuda":
        return False
    is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)
    if is_capturing is None:
        return False
    try:
        return bool(is_capturing())
    except Exception:  # noqa: BLE001 - backend without capture support
        return False


def _awq_shift_values(bits: int) -> list[int]:
    """Host-side extraction offsets in AWQ reverse lane order."""
    return [lane * bits for lane in AWQ_REVERSE_ORDER]


def _awq_shifts(device: torch.device, bits: int) -> torch.Tensor:
    """Return the cached four-bit extraction offsets for ``device``."""

    key = (device.type, device.index, bits)
    cached = _AWQ_SHIFTS_CACHE.get(key)
    if cached is not None:
        return cached
    if dynamo_is_compiling():
        # A traced graph cannot enter the Python lock. The value is a pure
        # function of device/bits, so derive it without publishing (a state
        # write); the eager warmup caches the same tensor for later calls.
        return _derive_awq_shifts(device, bits)
    capturing = _is_current_stream_capturing(device)
    with _AWQ_SHIFTS_LOCK:
        cached = _AWQ_SHIFTS_CACHE.get(key)
        if cached is None:
            if capturing:
                # Recorded, not run: return it uncached and let the graph own it.
                cached = _derive_awq_shifts(device, bits)
            elif device.type == "cuda":
                # A blocking copy from pinned host memory has completed when it
                # returns, so the published table is valid on every stream.
                host = torch.tensor(_awq_shift_values(bits), dtype=torch.int64).pin_memory()
                cached = host.to(device=device, non_blocking=False)
            else:
                # CPU and other backends run this arithmetic synchronously.
                cached = _derive_awq_shifts(device, bits)
            if not capturing:
                _AWQ_SHIFTS_CACHE[key] = cached
        return cached


def dequantize_gemm(qweight, qzeros, scales, bits, group_size):
    """Decode with the inference backend's per-device shift table."""
    shifts = _awq_shifts(qweight.device, bits) if bits == 4 else None
    return _decode_awq(qweight, qzeros, scales, bits, group_size, shifts=shifts, tile_bytes=_AWQ_DEQUANT_TILE_BYTES)
