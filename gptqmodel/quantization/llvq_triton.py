# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA kernels for LLVQ integer indexing and deterministic Golay shortlists."""

import torch
import triton
import triton.language as tl

from ..utils.triton_jit import jit
from .llvq_codec import COSET_BUCKET_SHIFT


@jit
def _walk_kernel(Input, Cosets, Order, Groups, Offsets, Values, Counts, Buckets, Output, N,
                 ENCODE: tl.constexpr, BLOCK: tl.constexpr, BUCKET_SHIFT: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = lane < N
    if ENCODE:
        coset = tl.load(Cosets + lane, active, 0).to(tl.int32)
        rank = tl.load(Offsets + coset)
    else:
        # Offsets contain 8192 coset starts followed by a terminal sentinel.
        shape = tl.load(Input + lane, active, 0) & ((1 << 47) - 1)
        coset = tl.load(Buckets + (shape >> BUCKET_SHIFT))
        coset_offset = tl.load(Offsets + coset)
        for step in tl.static_range(2):
            probe = coset + (2 >> step)
            offset = tl.load(Offsets + probe, probe < 8192, 1 << 47)
            advance = offset <= shape
            coset = tl.where(advance, probe, coset)
            coset_offset = tl.where(advance, offset, coset_offset)
        rank = shape - coset_offset

    group = tl.load(Groups + coset).to(tl.int32)
    parity = coset >> 12
    remaining = tl.full((BLOCK,), 192, tl.int32)
    # Five Golay weight classes have 0, 8, 12, 16, and 24 leading ones.
    wi = group % 5
    ones = tl.where(wi == 0, 0, tl.where(wi == 4, 24, 4 + wi * 4))
    for i in range(24):
        coord = tl.load(Order + (coset % 4096) * 24 + i).to(tl.int32)
        residue = (coset >> 12) + 2 * (i < ones)
        base = (((group * 24 + i) * 193 + remaining) * 2 + parity) * 7
        if ENCODE:
            x = tl.load(Input + lane * 24 + coord, active, 0).to(tl.int32)
            # Symbols in each residue class are spaced by four from -13 onward.
            j = (x + 13 - ((residue + 13) % 4)) // 4
            rank += tl.load(Counts + base + j - 1, j > 0, 0)
        else:
            # Count the seven cumulative endpoints at or below this suffix rank.
            j = tl.full((BLOCK,), 0, tl.int32)
            offset = tl.full((BLOCK,), 0, tl.int64)
            for bit in tl.static_range(3):
                probe = j + (4 >> bit)
                count = tl.load(Counts + base + probe - 1)
                advance = rank >= count
                j = tl.where(advance, probe, j)
                offset = tl.where(advance, count, offset)
            x = tl.load(Values + (group * 24 + i) * 7 + j).to(tl.int32)
            tl.store(Output + lane * 24 + coord, x, active)
            rank -= offset
        parity ^= ((x - residue) >> 2) & 1
        remaining -= x * x
    if ENCODE:
        tl.store(Output + lane, rank, active)


def walk(data, cosets, tables):
    encode = cosets is not None
    n = data.shape[0]
    shape = (n,) if encode else (n, 24)
    output = torch.empty(shape, device=data.device, dtype=torch.int64 if encode else torch.float32)
    if n:
        with torch.cuda.device(data.device):
            _walk_kernel[(triton.cdiv(n, 32),)](
                data.contiguous(), cosets if encode else data, tables.order, tables.group,
                tables.offsets, tables.values, tables.cumulative, tables.coset_buckets,
                output, n, encode, 32, COSET_BUCKET_SHIFT, num_warps=1,
            )
    return output


@jit
def _shortlist_kernel(Costs, Result, K: tl.constexpr):
    row = tl.program_id(0)
    pos = tl.arange(0, 4096)
    costs = tl.load(Costs + row * 4096 + pos)
    for i in tl.static_range(K):
        winner = tl.argmin(costs, axis=0, tie_break_left=True)
        tl.store(Result + row * K + i, winner)
        costs = tl.where(pos == winner, float("inf"), costs)


def shortlist(costs, k):
    result = torch.empty((costs.shape[0], k), dtype=torch.int64, device=costs.device)
    with torch.cuda.device(costs.device):
        _shortlist_kernel[(costs.shape[0],)](costs, result, k)
    return result
