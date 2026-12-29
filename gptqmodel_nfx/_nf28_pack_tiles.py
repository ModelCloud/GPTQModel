# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Construct the tiled NF28 representation directly from canonical groups."""

import torch
import triton
import triton.language as tl

from . import nf28
from ._nf28_planes import NF28Planes


@triton.jit
def cutlass_word(P, row, word, ROW_STRIDE: tl.constexpr, BYTE_STRIDE: tl.constexpr, ALIGNED: tl.constexpr):
    if ALIGNED:
        words = P.to(tl.pointer_type(tl.uint32))
        return tl.load(words + row.to(tl.int64) * (ROW_STRIDE // 4) + word)
    else:
        pos = row.to(tl.int64) * ROW_STRIDE + word * 4 * BYTE_STRIDE
        value = tl.load(P + pos).to(tl.uint32)
        for i in tl.static_range(1, 4):
            value |= tl.load(P + pos + i * BYTE_STRIDE).to(tl.uint32) << (8 * i)
        return value


@triton.jit
def cutlass_reverse(x, HIP: tl.constexpr):
    if HIP:
        return tl.inline_asm_elementwise("v_bfrev_b32 $0, $1;", constraints="=v,v",
                                         args=[x], dtype=tl.uint32, is_pure=True, pack=1)
    else:
        return tl.inline_asm_elementwise("brev.b32 $0, $1;", constraints="=r,r",
                                         args=[x], dtype=tl.uint32, is_pure=True, pack=1)


@triton.jit
def cutlass_canonical(P, E, k, n, BASE, ENTRIES, ROW: tl.constexpr,
               BYTE: tl.constexpr, ESC_ROW: tl.constexpr, ESC_COL: tl.constexpr, ALIGNED: tl.constexpr,
               HIP: tl.constexpr):
    lane = k % 8
    group = (k // 8) * 7
    w0 = cutlass_word(P, n, group, ROW, BYTE, ALIGNED)
    w1 = cutlass_word(P, n, group + 1, ROW, BYTE, ALIGNED)
    prefix = w0.to(tl.uint64) | (w1.to(tl.uint64) << 32)
    meta = cutlass_reverse((prefix >> (5 * lane)).to(tl.uint32), HIP) >> 27
    bit = 40 + 23 * lane
    first = cutlass_word(P, n, group + bit // 32, ROW, BYTE, ALIGNED)
    last = cutlass_word(P, n, group + tl.minimum(bit // 32 + 1, 6), ROW, BYTE, ALIGNED)
    window = first.to(tl.uint64) | (last.to(tl.uint64) << 32)
    mantissa = cutlass_reverse((window >> (bit % 32)).to(tl.uint32), HIP) >> 9
    bits = ((meta >> 4) << 31) | (((2 * BASE) + (meta & 15)) << 23) | mantissa
    escape = (w0 == 0) & ((w1 & 255) == 0)
    w2 = cutlass_word(P, n, group + 2, ROW, BYTE, ALIGNED)
    index = (w1 >> 8) | (w2 << 24)
    valid = index < ENTRIES
    raw = tl.load(E + index.to(tl.int64) * ESC_ROW + lane * ESC_COL, mask=escape & valid, other=0)
    return tl.where(escape, raw.to(tl.uint32), bits), escape & ~valid


@triton.jit
def cutlass_microtiles(correction):
    # Each correction row contains eight K lanes by sixteen N lanes.
    return tl.trans(tl.reshape(correction, (8, 8, 4, 16)), (0, 2, 1, 3)).reshape(32, 128)


@triton.jit
def cutlass_tile(P, E, tile, N: tl.constexpr, BASE, ENTRIES,
          ROW: tl.constexpr, BYTE: tl.constexpr, ESC_ROW: tl.constexpr, ESC_COL: tl.constexpr,
          ALIGNED: tl.constexpr, HIP: tl.constexpr):
    lane = tl.arange(0, 64)
    k = (tile // (N // 64)) * 64 + lane[:, None]
    n = (tile % (N // 64)) * 64 + lane[None, :]
    bits, invalid = cutlass_canonical(P, E, k, n, BASE, ENTRIES, ROW, BYTE, ESC_ROW, ESC_COL, ALIGNED, HIP)
    delta = ((bits >> 23) & 255).to(tl.int32) - 2 * BASE
    correction = cutlass_microtiles(delta >> 4)
    flagged = tl.max((correction != 0).to(tl.int32), axis=1)
    return bits, delta, correction, flagged, invalid


@triton.jit
def cutlass_scan(P, E, Counts, Status, N: tl.constexpr, BASE, ENTRIES,
          ROW: tl.constexpr, BYTE: tl.constexpr, ESC_ROW: tl.constexpr, ESC_COL: tl.constexpr,
          ALIGNED: tl.constexpr, HIP: tl.constexpr, TILES: tl.constexpr):
    tile = tl.program_id(0)
    bits, _, _, flagged, invalid = cutlass_tile(P, E, tile, N, BASE, ENTRIES, ROW, BYTE, ESC_ROW, ESC_COL, ALIGNED, HIP)
    magnitude = bits & 0x7fffffff
    tl.store(Counts + tile, tl.sum(flagged, axis=0))
    nonzero = magnitude != 0
    standard = nonzero & ((magnitude < (101 << 23)) | (magnitude > 0x41700000))
    doubled = nonzero & ((magnitude < (100 << 23)) | (magnitude > 0x40f00000))
    tl.store(Status + tile, tl.max(tl.reshape(standard.to(tl.int32), (4096,)), axis=0))
    tl.store(Status + TILES + tile, tl.max(tl.reshape(doubled.to(tl.int32), (4096,)), axis=0))
    tl.store(Status + 2 * TILES + tile, tl.max(tl.reshape(invalid.to(tl.int32), (4096,)), axis=0))


@triton.jit
def cutlass_write(P, E, Prefix, High, Mid, Tail, Ids, Corrections, first_tile, first_id,
           N: tl.constexpr, BASE, ENTRIES,
           ROW: tl.constexpr, BYTE: tl.constexpr, ESC_ROW: tl.constexpr, ESC_COL: tl.constexpr,
          ALIGNED: tl.constexpr, HIP: tl.constexpr):
    local_tile = tl.program_id(0)
    tile = local_tile + first_tile
    lane = tl.arange(0, 64)
    bits, delta, correction, flagged, _ = cutlass_tile(P, E, tile, N, BASE, ENTRIES, ROW, BYTE, ESC_ROW, ESC_COL, ALIGNED, HIP)
    offset = local_tile * 4096 + lane[:, None] * 64 + lane[None, :]
    upper = ((bits >> 16) & 32768) | ((delta & 15) << 11) | ((bits >> 12) & 2047)
    tl.store(High + offset, upper)
    tl.store(Mid + offset, (bits >> 4) & 255)
    even, odd = tl.split(tl.reshape(bits & 15, (64, 32, 2)))
    tl.store(Tail + local_tile * 2048 + lane[:, None] * 32 + tl.arange(0, 32)[None, :], even | (odd << 4))

    prior = tl.load(Prefix + tile - 1, mask=tile != 0, other=0)
    ids = prior + tl.cumsum(flagged, axis=0)
    tl.store(Ids + local_tile * 32 + tl.arange(0, 32), tl.where(flagged != 0, ids, 0))
    tl.store(Corrections + (ids[:, None] - first_id) * 128 + tl.arange(0, 128)[None, :], correction,
             mask=flagged[:, None] != 0)


def prepare_tiles(packed, escapes, exp_base, n, k, *, stage_on_cpu=False):
    """Build 64-by-64 tiles with bounded scratch, or return None for the tagged layout."""
    if (not packed.is_cuda or min(n, k) <= 0 or n % 64 or k % 64 or k * n >= 2**31
            or packed.is_neg() or escapes.is_neg()):
        return None
    if (packed.dtype != torch.uint8 or packed.shape != (n, k // 8 * nf28.GROUP_BYTES) or escapes.dtype != torch.int32
            or escapes.ndim != 2 or escapes.shape[1] != 8 or escapes.device != packed.device
            or not 0 <= exp_base <= nf28.SPEC.max_exp_base):
        raise ValueError("invalid NF28 packed operands")
    tiles = k * n // 4096
    device = packed.device
    aligned = packed.data_ptr() % 4 == 0 and packed.stride(0) % 4 == 0 and packed.stride(1) == 1
    args = (n, exp_base, escapes.shape[0], *packed.stride(), *escapes.stride(), aligned, bool(torch.version.hip))
    with torch.cuda.device(device):
        counts = torch.empty(tiles, dtype=torch.int32, device=device)
        status = torch.empty((3, tiles), dtype=torch.uint8, device=device)
        cutlass_scan[(tiles,)](packed, escapes, counts, status, *args, tiles, num_warps=4, enable_fp_fusion=False)
        prefix = torch.cumsum(counts, dim=0, dtype=torch.int32)
        count, unsafe, unsafe_doubled, invalid = torch.cat((prefix[-1:], status.amax(1).int())).tolist()
        if invalid:
            raise ValueError("escape index out of range")
        ids_bytes = tiles * 32 * 2
        total_bytes = ids_bytes + (count + 1) * 128
        safe = not unsafe or not unsafe_doubled
        if count > 32767 or total_bytes >= n * k // 2 or (torch.version.hip and not safe):
            return None

        if stage_on_cpu and not safe:
            return None
        output_device = "cpu" if stage_on_cpu else device
        high = torch.empty((k, n), dtype=torch.uint16, device=output_device)
        mid = torch.empty((k, n), dtype=torch.uint8, device=output_device)
        tail = torch.empty((k, n // 2), dtype=torch.uint8, device=output_device)
        data = torch.empty(total_bytes, dtype=torch.uint8, device=output_device)
        ids = data[:ids_bytes].view(torch.int16)
        corrections = data[ids_bytes:].view(torch.int8)
        corrections[:128].zero_()
        if stage_on_cpu:
            # Stage one MiB of tiled data at a time, preserving global correction indices.
            slab = 64
            ends = prefix[slab - 1::slab].tolist()
            if tiles % slab:
                ends.append(count)
            previous = 0
            for start, last in zip(range(0, tiles, slab), ends):
                stop = min(start + slab, tiles)
                destinations = [tensor.flatten()[start * width:stop * width] for tensor, width in
                                ((high, 4096), (mid, 4096), (tail, 2048), (ids, 32))]
                destinations.append(corrections[(previous + 1) * 128:(last + 1) * 128])
                buffers = [torch.empty_like(part, device=device) for part in destinations]
                cutlass_write[(stop - start,)](packed, escapes, prefix, *buffers, start, previous + 1,
                                        *args, num_warps=4, enable_fp_fusion=False)
                for part, buffer in zip(destinations, buffers):
                    part.copy_(buffer)
                del buffers, buffer
                previous = last
        else:
            cutlass_write[(tiles,)](packed, escapes, prefix, high, mid, tail, ids, corrections, 0, 0,
                             *args, num_warps=4, enable_fp_fusion=False)
        return NF28Planes(high, mid, tail, data.view(torch.int32), -2, exp_base, safe, 4096 if not unsafe else 8192)


def prepare_tiles_host(packed, escapes, exp_base, n, k):
    """Stage immutable canonical GPU weights into compact tiled CPU buffers."""
    return prepare_tiles(packed, escapes, exp_base, n, k, stage_on_cpu=True)
