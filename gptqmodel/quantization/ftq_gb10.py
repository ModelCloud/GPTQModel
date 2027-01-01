# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent FTQ v1 projection and encoding kernels tuned for NVIDIA GB10 (SM 12.1)."""

import ctypes
import functools
from pathlib import Path

import torch
import triton.language as tl

from ..utils.triton_jit import jit
from .ftq import _rate_layout


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[2] / "gptqmodel_ext/ftq/reduce.cu"
_TYPES = (ctypes.c_void_p,) * 4 + (ctypes.c_longlong,) + (ctypes.c_int,) * 3
_DTYPES = (torch.float32, torch.float16, torch.bfloat16, None)
# One token row of FP32 split-K partials can still exceed this budget when a
# layer has an unusually wide output; otherwise a projection never stages more
# than one bounded token slice at a time.
_PARTIAL_SCRATCH_BYTES = 64 * 1024 * 1024
# The portable fallback sums the split axis and forms the gated product one
# bounded row slice at a time; the native reducer writes directly to output.
_REDUCE_SCRATCH_BYTES = 16 * 1024 * 1024
_MAX_GRID_Z = 65535


@functools.cache
def _reducer(device, dtype, bias, gated):
    return compile_cuda(_SOURCE, b"cutlass_ftq_reduce", [
        "-arch=sm_121", f"-DOUTPUT={_DTYPES.index(dtype)}", f"-DBIAS={_DTYPES.index(bias)}",
        f"-DGATED={int(gated)}",
    ])


def _ceil_div(n, d):
    return (n + d - 1) // d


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
        1 << _ceil_div(nc, 8),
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
    PLANE_OFFSET,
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
    task_and_projection = PLANE_OFFSET + tl.program_id(2)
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


def _reduce(partials, bias, plan, result, groups, tile, tasks):
    banks, splits, tokens, columns = partials.shape
    experts = len(groups) if groups is not None else 1
    if driver is None or tasks > _MAX_GRID_Z or torch.compiler.is_compiling() or columns >= 2**31:
        if torch.compiler.is_compiling():
            total = partials.sum(1)
            if bias is not None:
                offset = 0
                for expert, count in enumerate(groups if groups is not None else (tokens,)):
                    total[:, offset:offset + count].add_(
                        bias.reshape(banks, experts, 1, columns)[:, expert]
                    )
                    offset += count
            result.copy_(total[0] if banks == 1 else torch.nn.functional.silu(total[0]) * total[1])
            return
        planes = banks + (2 if banks == 2 else 0)
        row_bytes = planes * columns * 4
        rows_per_chunk = max(1, _REDUCE_SCRATCH_BYTES // row_bytes)
        bias_planes = None
        bounds = None
        if bias is not None:
            bias_planes = bias.reshape(banks, experts, 1, columns)
            if groups is not None:
                bounds = []
                start = 0
                for count in groups:
                    bounds.append((start, start + count))
                    start += count
        for lo in range(0, tokens, rows_per_chunk):
            hi = min(lo + rows_per_chunk, tokens)
            total = partials[:, :, lo:hi].sum(1)
            if bias is not None:
                offset = 0
                for expert, (start, end) in enumerate(
                    bounds if bounds is not None else ((0, tokens),)
                ):
                    count = max(0, min(hi, end) - max(lo, start))
                    if count:
                        total[:, offset : offset + count].add_(bias_planes[:, expert])
                        offset += count
            destination = result[lo:hi]
            destination.copy_(
                total[0] if banks == 1 else torch.nn.functional.silu(total[0]) * total[1]
            )
        return
    if bias is not None:
        bias = bias.contiguous()
    with torch.cuda.device(result.device):
        _, kernel = _reducer(result.device, result.dtype, None if bias is None else bias.dtype, banks == 2)
        args = (
            partials.data_ptr(), bias.data_ptr() if bias is not None else 0,
            plan.data_ptr() if groups is not None else 0, result.data_ptr(), tokens, columns, experts, splits,
        )
        stream = torch.cuda.current_stream(result.device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, (columns + 127) // 128, tile, tasks,
                                     128, 1, 1, 0, stream, (args, _TYPES), 0))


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
    """Fused compressed matmul with bounded per-call split partials.

    Token slices bound the FP32 split-K staging plane.  Every output row still
    runs the same single-row arithmetic and split reduction order as an
    unchunked launch, so slicing changes only the launch grid.
    """
    tokens, k = x.shape
    if not tokens:
        return torch.empty((0, out_features), device=x.device, dtype=output_dtype)
    x = x.contiguous()
    nc, fine = _rate_layout(rate)
    maximum = max(groups) if groups is not None else tokens
    bm, bn, bk = (1, 16, 128) if maximum <= 4 else (16, 32, 32)
    n_tiles = _ceil_div(out_features, bn)
    experts = len(groups) if groups is not None else 1
    projections = 2 if gated else 1
    if groups is not None:
        routes = []
        ranges = []
        start = 0
        for expert, count in enumerate(groups):
            end = start + count
            ranges.append((start, end))
            routes.extend((expert, offset, min(offset + bm, end)) for offset in range(start, end, bm))
            start = end
        plan = torch.tensor(routes, dtype=torch.int32, device=x.device)
        tasks = len(routes)
    else:
        plan = x
        routes = None
        ranges = None
        tasks = _ceil_div(tokens, bm)
    # Keep enough CTAs in flight on GB10's 48 SMs, then bound the split-output cost.
    k_blocks = _ceil_div(k, bk)
    desired_splits = _ceil_div(384 if bm == 1 else 192, tasks * n_tiles * projections)
    splits = min(k_blocks, max(1, desired_splits), 16 if bm == 1 else 8)
    k_tiles = _ceil_div(k_blocks, splits)
    splits = _ceil_div(k_blocks, k_tiles)
    direct = splits == 1 and not gated
    result = torch.empty((tokens, out_features), device=x.device, dtype=output_dtype)
    bias_arg = bias if bias is not None else result
    lut_values = lut.shape[-2] * 2
    pad_k = _ceil_div(k, 16) * 16
    pad_n = scales.shape[-1]
    shift = 31 - ((lut_values // 2).bit_length() - 1)
    int8 = lut.dtype == torch.int8

    def launch(x_in, plan_in, partials_in, tokens_in, tasks_in):
        # Keep the full task count for bank selection even when a launch
        # boundary falls inside the second projection of a gated product.
        total_planes = tasks_in * projections
        for offset in range(0, total_planes, _MAX_GRID_Z):
            planes = min(total_planes - offset, _MAX_GRID_Z)
            _project[(n_tiles, splits, planes)](
                x_in,
                payload,
                payload.view(torch.int32),
                scales,
                lut,
                plan_in,
                bias_arg,
                partials_in,
                tokens_in,
                k,
                out_features,
                pad_k,
                pad_n,
                experts,
                tasks_in,
                offset,
                splits,
                k_tiles,
                rate,
                nc,
                fine,
                delta,
                shift,
                lut_values,
                int8,
                groups is not None,
                direct and bias is not None,
                bm,
                bn,
                bk,
                enable_fp_fusion=False,
                num_warps=4,
            )

    if direct:
        launch(x, plan, result, tokens, tasks)
        return result

    row_bytes = projections * splits * out_features * 4
    chunk_tokens = max(1, _PARTIAL_SCRATCH_BYTES // row_bytes)
    if groups is None:
        if tokens <= chunk_tokens:
            partials = torch.empty(
                (projections, splits, tokens, out_features), device=x.device, dtype=torch.float32
            )
            launch(x, x, partials, tokens, tasks)
            _reduce(partials, bias, x, result, None, bm, tasks)
            return result
        for lo in range(0, tokens, chunk_tokens):
            hi = min(lo + chunk_tokens, tokens)
            span = hi - lo
            chunk_tasks = _ceil_div(span, bm)
            partials = torch.empty(
                (projections, splits, span, out_features), device=x.device, dtype=torch.float32
            )
            x_chunk = x[lo:hi]
            launch(x_chunk, x_chunk, partials, span, chunk_tasks)
            _reduce(partials, bias, x_chunk, result[lo:hi], None, bm, chunk_tasks)
            del partials
        return result

    # A single full tile may exceed the scratch budget for very wide layers.
    # Mask its tail while retaining the original projection block and K splits.
    if chunk_tokens < bm:
        routes = [
            (expert, row, min(row + chunk_tokens, end))
            for expert, start, end in routes
            for row in range(start, end, chunk_tokens)
        ]
        plan = torch.tensor(routes, dtype=torch.int32, device=x.device)
        tasks = len(routes)
    tasks_per_chunk = max(1, chunk_tokens // bm)
    if tasks_per_chunk >= tasks:
        partials = torch.empty(
            (projections, splits, tokens, out_features), device=x.device, dtype=torch.float32
        )
        launch(x, plan, partials, tokens, tasks)
        _reduce(partials, bias, plan, result, groups, bm, tasks)
        return result
    for first in range(0, tasks, tasks_per_chunk):
        last = min(first + tasks_per_chunk, tasks)
        lo = routes[first][1]
        hi = routes[last - 1][2]
        span = hi - lo
        chunk_plan = plan[first:last].clone()
        chunk_plan[:, 1] -= lo
        chunk_plan[:, 2] -= lo
        chunk_groups = tuple(
            max(0, min(hi, end) - max(lo, begin)) for begin, end in ranges
        )
        chunk_tasks = last - first
        partials = torch.empty(
            (projections, splits, span, out_features), device=x.device, dtype=torch.float32
        )
        x_chunk = x[lo:hi]
        launch(x_chunk, chunk_plan, partials, span, chunk_tasks)
        _reduce(
            partials, bias, chunk_plan, result[lo:hi], chunk_groups, bm, chunk_tasks
        )
        del partials, chunk_plan
    return result
