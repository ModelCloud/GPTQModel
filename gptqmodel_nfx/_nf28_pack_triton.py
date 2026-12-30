# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Construct the tiled NF28 representation directly from canonical groups."""

import triton
import triton.language as tl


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
