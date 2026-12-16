# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent FTQ v1 Triton kernels tuned for NVIDIA GB10 (SM 12.1)."""

import functools

import torch
import triton
import triton.language as tl

from ..utils.triton_jit import jit
from .ftq import _rate_layout


@functools.lru_cache(maxsize=None)
def _is_gb10(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) == (12, 1)


def supported(device: torch.device) -> bool:
    return device.type == "cuda" and torch.version.hip is None and _is_gb10(device)


@jit
def _coarse_pair(Lut, state, SHIFT: tl.constexpr, INT8: tl.constexpr):
    hashed = state.to(tl.uint32) * 0x61C88647
    index = (hashed & 0x7FFFFFFF) >> SHIFT
    a = tl.load(Lut + 2 * index).to(tl.float32)
    b = tl.load(Lut + 2 * index + 1).to(tl.float32)
    if INT8:
        a, b = a * (1.0 / 64), b * (1.0 / 64)
    return tl.where((hashed & 0x8000) != 0, -a, a), tl.where((hashed & 0x80000000) != 0, -b, b)


@jit
def _round_grid(error, DELTA: tl.constexpr, LEVELS: tl.constexpr):
    grid = tl.clamp(tl.div_rn(error, DELTA) + (LEVELS * 0.5), 0.0, LEVELS)
    return tl.inline_asm_elementwise("cvt.rni.s32.f32 $0, $1;", "=r,f", [grid], tl.int32, True, 1)


@jit
def _beam_search(
    Tiles,
    Lut,
    History,
    Symbols,
    NC: tl.constexpr,
    LEVELS: tl.constexpr,
    DELTA: tl.constexpr,
    SHIFT: tl.constexpr,
    INT8: tl.constexpr,
    BRANCHES: tl.constexpr,
    BEAM: tl.constexpr,
):
    tile = tl.program_id(0)
    beam = tl.arange(0, BEAM)
    branch = tl.arange(0, BRANCHES)
    lane = tl.arange(0, BEAM * BRANCHES)
    boundary = 0
    for stage in tl.static_range(2):
        states = tl.full((BEAM,), 0, tl.int32) + boundary
        scores = tl.where(beam == 0, 0.0, float("inf"))
        for step in range(128):
            start = step * NC // 8
            end = (step + 1) * NC // 8
            width = end - start
            if stage == 0:
                free = width
                suffix = 0
            else:
                free = tl.minimum(width, tl.maximum(0, 16 * NC - 16 - start))
                forced = width - free
                suffix = (boundary >> tl.minimum(16 * NC - end, 16)) & ((1 << forced) - 1)
            symbol = (branch << (width - free)) | suffix
            candidate = ((states[:, None] << width) | symbol[None, :]) & 0xFFFF
            a, b = _coarse_pair(Lut, candidate, SHIFT, INT8)
            target_a = tl.load(Tiles + tile * 256 + step * 2)
            target_b = tl.load(Tiles + tile * 256 + step * 2 + 1)
            da, db = target_a - a, target_b - b
            if LEVELS:
                da = da - DELTA * (_round_grid(da, DELTA, LEVELS) - LEVELS * 0.5)
                db = db - DELTA * (_round_grid(db, DELTA, LEVELS) - LEVELS * 0.5)
            score = scores[:, None] + (da * da + db * db)
            score = tl.where(branch[None, :] < (1 << free), score, float("inf"))
            # Nonnegative FP32 costs sort as unsigned bits. The low bits encode
            # the parent/symbol order used to resolve exact ties in the Torch beam.
            keys = (tl.reshape(score, (BEAM * BRANCHES,)).to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | lane
            best = tl.topk(keys, BEAM, descending=False)
            choice = best.to(tl.uint32).to(tl.int32)
            scores = (best >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
            parent = choice // BRANCHES
            states = tl.gather(tl.reshape(candidate, (BEAM * BRANCHES,)), choice, 0)
            if stage == 1:
                link = (parent << 8) | (states & ((1 << width) - 1))
                tl.store(History + (tile * 128 + step) * BEAM + beam, link)
        if stage == 0:
            boundary = tl.sum(tl.where(beam == 0, states, 0), axis=0)
    slot = 0
    for reverse in range(128):
        step = 127 - reverse
        link = tl.load(History + (tile * 128 + step) * BEAM + slot).to(tl.int32)
        tl.store(Symbols + tile * 128 + step, link & 255)
        slot = link >> 8


def search(tiles: torch.Tensor, rate: int, delta: float, lut: torch.Tensor) -> torch.Tensor:
    # A tile owns one CTA. Keep the beam on-chip and retain only predecessor links.
    nc, fine_bits = _rate_layout(rate)
    count = tiles.shape[0]
    history = torch.empty((count, 128, 16), device=tiles.device, dtype=torch.int16)
    symbols = torch.empty((count, 128), device=tiles.device, dtype=torch.uint8)
    _beam_search[(count,)](
        tiles,
        lut,
        history,
        symbols,
        nc,
        (1 << fine_bits) - 1,
        delta,
        31 - (lut.shape[0].bit_length() - 1),
        lut.dtype == torch.int8,
        1 << triton.cdiv(nc, 8),
        16,
        enable_fp_fusion=False,
        num_warps=4 if nc > 32 else 2,
    )
    return symbols


@jit
def _fine_plane(Payload, tile, row, col, valid, START: tl.constexpr, BITS: tl.constexpr):
    byte = tl.load(Payload + tile + START + row * (2 * BITS) + col * BITS // 8, valid, other=0)
    return (byte.to(tl.int32) >> (col * BITS % 8)) & ((1 << BITS) - 1)


@jit
def _weight(
    Payload,
    Words,
    Scales,
    Lut,
    row,
    col,
    valid,
    PAD_K: tl.constexpr,
    RATE: tl.constexpr,
    NC: tl.constexpr,
    FINE: tl.constexpr,
    DELTA: tl.constexpr,
    SHIFT: tl.constexpr,
    INT8: tl.constexpr,
):
    tile = ((row // 16) * (PAD_K // 16) + col // 16).to(tl.int64)
    r, c = row % 16, col % 16
    start = ((r * 8 + c // 2 + 1) * NC // 8) - 16
    first = start >> 5
    local = (first + NC // 2) % (NC // 2)
    off = start & 31
    a = tl.load(Words + tile * RATE + local, valid, other=0).to(tl.uint32)
    b = tl.load(Words + tile * RATE + (local + 1) % (NC // 2), valid, other=0).to(tl.uint32)
    state = ((a << off) | tl.where(off == 0, 0, b >> ((32 - off) % 32))) >> 16
    left, right = _coarse_pair(Lut, state, SHIFT, INT8)
    weight = tl.where(c % 2 == 0, left, right)
    if FINE:
        base = tile * (4 * RATE)
        if FINE >= 4:
            # Two nibble planes hold the low four bits for columns 0–7 and 8–15.
            byte = tl.load(Payload + base + 2 * NC + (c // 8) * 64 + r * 4 + (c % 8) // 2, valid, other=0)
            fine = (byte.to(tl.int32) >> ((c % 2) * 4)) & 15
            if FINE > 4:
                fine |= _fine_plane(Payload, base, r, c, valid, 2 * NC + 128, FINE - 4) << 4
        else:
            fine = _fine_plane(Payload, base, r, c, valid, 2 * NC, min(FINE, 2))
            if FINE == 3:
                fine |= _fine_plane(Payload, base, r, c, valid, 2 * NC + 64, 1) << 2
        weight = weight + DELTA * (fine - ((1 << FINE) - 1) * 0.5)
    return weight * tl.load(Scales + row, valid, other=0).to(tl.float32)


@jit
def _route(Plan, task, TOKENS, BM: tl.constexpr, GROUPED: tl.constexpr):
    if GROUPED:
        expert = tl.load(Plan + task * 3)
        start = tl.load(Plan + task * 3 + 1)
        end = tl.load(Plan + task * 3 + 2)
    else:
        expert, start, end = 0, task * BM, TOKENS
    return expert, start, end


@jit(do_not_specialize=["TOKENS", "TASKS", "SPLITS", "K_TILES"])
def _project(
    X,
    Payload,
    Words,
    Scales,
    Lut,
    Plan,
    Bias,
    Partials,
    TOKENS,
    K: tl.constexpr,
    N: tl.constexpr,
    PAD_K: tl.constexpr,
    PAD_N: tl.constexpr,
    EXPERTS: tl.constexpr,
    TASKS,
    SPLITS,
    K_TILES,
    RATE: tl.constexpr,
    NC: tl.constexpr,
    FINE: tl.constexpr,
    DELTA: tl.constexpr,
    SHIFT: tl.constexpr,
    LUT_VALUES: tl.constexpr,
    INT8: tl.constexpr,
    GROUPED: tl.constexpr,
    DIRECT_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    task_and_projection = tl.program_id(2)
    projection = task_and_projection // TASKS
    expert, start, end = _route(Plan, task_and_projection % TASKS, TOKENS, BM, GROUPED)
    bank = projection * EXPERTS + expert
    words_per_matrix: tl.constexpr = PAD_K * PAD_N // 256 * RATE
    Payload += bank.to(tl.int64) * (4 * words_per_matrix)
    Words += bank.to(tl.int64) * words_per_matrix
    Scales += bank.to(tl.int64) * PAD_N
    Lut += bank.to(tl.int64) * LUT_VALUES
    split = tl.program_id(1)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k_lane = tl.arange(0, BK)
    Partials += ((projection * SPLITS + split).to(tl.int64) * TOKENS) * N
    if DIRECT_BIAS:
        bias = tl.load(Bias + expert.to(tl.int64) * N + n, n < N, other=0).to(tl.float32)
    if BM == 1:
        accum = tl.full((BN, BK), 0, tl.float32)
        for block in range(K_TILES):
            k = (split * K_TILES + block) * BK + k_lane
            x = tl.load(X + start.to(tl.int64) * K + k, k < K, other=0).to(tl.float32)
            w = _weight(
                Payload,
                Words,
                Scales,
                Lut,
                n[:, None],
                k[None, :],
                (n[:, None] < N) & (k[None, :] < K),
                PAD_K,
                RATE,
                NC,
                FINE,
                DELTA,
                SHIFT,
                INT8,
            )
            accum = tl.fma(w, x[None, :], accum)
        value = tl.sum(accum, axis=1)
        if DIRECT_BIAS:
            value += bias
        tl.store(Partials + start.to(tl.int64) * N + n, value, n < N)
    else:
        m = start + tl.arange(0, BM)
        accum = tl.full((BM, BN), 0, tl.float32)
        for block in range(K_TILES):
            k = (split * K_TILES + block) * BK + k_lane
            a = tl.load(
                X + m[:, None].to(tl.int64) * K + k[None, :], (m[:, None] < end) & (k[None, :] < K), other=0
            ).to(tl.float32)
            b = _weight(
                Payload,
                Words,
                Scales,
                Lut,
                n[None, :],
                k[:, None],
                (n[None, :] < N) & (k[:, None] < K),
                PAD_K,
                RATE,
                NC,
                FINE,
                DELTA,
                SHIFT,
                INT8,
            )
            accum = tl.dot(a, b, accum, input_precision="tf32x3")
        if DIRECT_BIAS:
            accum += bias[None, :]
        tl.store(Partials + m[:, None].to(tl.int64) * N + n[None, :], accum, (m[:, None] < end) & (n[None, :] < N))


@jit
def _sum_splits(
    Partials,
    Bias,
    element,
    expert,
    col,
    valid,
    TOKENS,
    N: tl.constexpr,
    SPLITS,
    SPLIT_BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    split = tl.arange(0, SPLIT_BLOCK)
    part = tl.load(
        Partials + split[:, None].to(tl.int64) * (TOKENS * N) + element[None, :],
        (split[:, None] < SPLITS) & valid[None, :],
        other=0,
    )
    total = tl.sum(part, axis=0)
    if HAS_BIAS:
        total += tl.load(Bias + expert.to(tl.int64) * N + col, valid, other=0).to(tl.float32)
    return total


@jit(do_not_specialize=["TOKENS", "SPLITS"])
def _project_epilogue(
    Partials,
    Bias,
    Plan,
    Output,
    TOKENS,
    N: tl.constexpr,
    EXPERTS: tl.constexpr,
    SPLITS,
    SPLIT_BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GATED: tl.constexpr,
    GROUPED: tl.constexpr,
    BM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    expert, start, end = _route(Plan, tl.program_id(1), TOKENS, BM, GROUPED)
    local = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = local % N
    element = start.to(tl.int64) * N + local
    valid = (local < BM * N) & (start + local // N < end)
    gate = _sum_splits(Partials, Bias, element, expert, col, valid, TOKENS, N, SPLITS, SPLIT_BLOCK, HAS_BIAS)
    if GATED:
        up = _sum_splits(
            Partials + SPLITS.to(tl.int64) * TOKENS * N,
            Bias + EXPERTS * N,
            element,
            expert,
            col,
            valid,
            TOKENS,
            N,
            SPLITS,
            SPLIT_BLOCK,
            HAS_BIAS,
        )
        gate = (gate / (1.0 + tl.exp(-gate))) * up
    tl.store(Output + element, gate, valid)


def project(
    x: torch.Tensor,
    payload: torch.Tensor,
    scales: torch.Tensor,
    lut: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    out_features: int,
    rate: int,
    delta: float,
    output_dtype: torch.dtype,
    groups: tuple[int, ...] | None = None,
    gated: bool = False,
) -> torch.Tensor:
    """Fused compressed matmul. The only globally stored scratch is split output."""
    tokens, k = x.shape
    nc, fine = _rate_layout(rate)
    maximum = max(groups) if groups is not None else tokens
    bm, bn, bk = (1, 16, 128) if maximum <= 4 else (16, 32, 32)
    n_tiles = triton.cdiv(out_features, bn)
    experts = len(groups) if groups is not None else 1
    projections = 2 if gated else 1
    if groups is not None:
        routes = []
        start = 0
        for expert, count in enumerate(groups):
            end = start + count
            routes.extend((expert, offset, end) for offset in range(start, end, bm))
            start = end
        plan = torch.tensor(routes, dtype=torch.int32, device=x.device)
        tasks = len(routes)
    else:
        plan = x
        tasks = triton.cdiv(tokens, bm)
    # Keep enough CTAs in flight on GB10's 48 SMs, then bound the split-output cost.
    k_blocks = triton.cdiv(k, bk)
    desired_splits = triton.cdiv(384 if bm == 1 else 192, tasks * n_tiles * projections)
    splits = min(k_blocks, max(1, desired_splits), 16 if bm == 1 else 8)
    k_tiles = triton.cdiv(k_blocks, splits)
    splits = triton.cdiv(k_blocks, k_tiles)
    direct = splits == 1 and not gated
    result = torch.empty((tokens, out_features), device=x.device, dtype=output_dtype)
    partials = (
        result
        if direct
        else torch.empty((projections, splits, tokens, out_features), device=x.device, dtype=torch.float32)
    )
    bias_arg = bias if bias is not None else result
    lut_values = lut.shape[-2] * 2
    _project[(n_tiles, splits, tasks * projections)](
        x.contiguous(),
        payload,
        payload.view(torch.int32),
        scales,
        lut,
        plan,
        bias_arg,
        partials,
        tokens,
        k,
        out_features,
        triton.cdiv(k, 16) * 16,
        scales.shape[-1],
        experts,
        tasks,
        splits,
        k_tiles,
        rate,
        nc,
        fine,
        delta,
        31 - ((lut_values // 2).bit_length() - 1),
        lut_values,
        lut.dtype == torch.int8,
        groups is not None,
        direct and bias is not None,
        bm,
        bn,
        bk,
        enable_fp_fusion=False,
        num_warps=4,
    )
    if not direct:
        _project_epilogue[(triton.cdiv(bm * out_features, 128), tasks)](
            partials,
            bias_arg,
            plan,
            result,
            tokens,
            out_features,
            experts,
            splits,
            triton.next_power_of_2(splits),
            bias is not None,
            gated,
            groups is not None,
            bm,
            128,
            num_warps=4,
        )
    return result
