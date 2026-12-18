# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MLX/Metal codec primitives for SealKV 10-bit circular windows."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from ..quantization.mlx_llvq import llvq_rotate_mlx
from .turboquant_mlx import _pack_codes


_REPLAY_THREADS = 256
_REPLAY_SPANS = 4
_CACHE_REPLAY_ROWS = 4

_REPLAY_HELPERS = r"""
template <uint BITS, uint BYTES>
inline uint sealkv_window(const device uchar* codes, uint index) {
    uint bit = index * BITS;
    uint byte = bit >> 3;
    uint shift = bit & 7u;
    uint window = uint(codes[byte]) | (uint(codes[(byte + 1u) % BYTES]) << 8);
    if (BITS == 3 && shift == 7u) window |= uint(codes[(byte + 2u) % BYTES]) << 16;
    return (window >> shift) & 1023u;
}

template <uint M>
inline float sealkv_inverse(float value, uint lane, threadgroup float* scratch) {
    for (uint width = 1u; width < 32u && width < M; width <<= 1u) {
        float other = simd_shuffle_xor(value, width);
        value = (lane & width) == 0u ? value + other : other - value;
    }
    for (uint width = 32u, stage = 0u; width < M; width <<= 1u, ++stage) {
        uint slot = (stage & 1u) * M;
        scratch[slot + lane] = value;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float other = scratch[slot + (lane ^ width)];
        value = (lane & width) == 0u ? value + other : other - value;
    }
    return value * metal::rsqrt(float(M));
}

template <uint M>
inline void sealkv_hadamard_registers(thread float* values, uint lane) {
    #pragma unroll
    for (uint width = 1u; width < 32u; width <<= 1u) {
        #pragma unroll
        for (uint i = 0; i < M / 32u; ++i) {
            float other = simd_shuffle_xor(values[i], width);
            values[i] = (lane & width) == 0u ? values[i] + other : other - values[i];
        }
    }
    #pragma unroll
    for (uint width = 1u; width < M / 32u; width <<= 1u) {
        #pragma unroll
        for (uint i = 0; i < M / 64u; ++i) {
            uint index = 2u * (i & ~(width - 1u)) + (i & (width - 1u));
            float left = values[index];
            float right = values[index + width];
            values[index] = left + right;
            values[index + width] = left - right;
        }
    }
}
"""


@lru_cache(maxsize=1)
def _encode_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_sealkv_encode",
        input_names=["rows", "book", "rho"],
        output_names=["output"],
        source=r"""
            #pragma clang fp contract(off)
            constexpr uint states = 1u << (10u - BITS);
            constexpr uint branches = 1u << BITS;
            constexpr uint mask = branches - 1u;
            constexpr uint bootstrap = 10u / BITS + 1u;
            // Adjacent states have the same predecessor for each branch.
            // One thread updates both costs and records both choices.
            constexpr uint threads = states / 2u;
            constexpr uint trace_size = (D / 8u) * threads;
            uint row = threadgroup_position_in_grid.x;
            uint lane = thread_position_in_threadgroup.x;
            uint first_state = lane * 2u;
            threadgroup float2 cost[2][threads];
            threadgroup float minima[threads / 32u];
            threadgroup ushort winners[threads / 32u];
            threadgroup float samples[D];
            threadgroup ushort2 trace_lo[trace_size];
            threadgroup ushort2 trace_hi[BITS == 2 ? 1u : trace_size];
            float2 levels[branches];
            #pragma unroll
            for (uint b = 0; b < branches; ++b) {
                uint index = b * states + first_state;
                levels[b] = float2(book[index], book[index + 1u]);
            }
            if (NORMALIZE) {
                float norm = rho[row];
                for (uint i = lane; i < D; i += threads) {
                    samples[i] = 2.0f * rows[ulong(row) * D + i] / norm;
                }
            }
            cost[0][lane] = float2(0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = 0; i < bootstrap; ++i) {
                uint coord = bootstrap - 1u - i;
                float x = NORMALIZE ? samples[coord] : rows[ulong(row) * D + coord];
                uint bank = i & 1u;
                float2 best = float2(INFINITY);
                #pragma unroll
                for (uint b = 0; b < branches; ++b) {
                    float2 delta = levels[b] - x;
                    uint pred = (b * states + first_state) >> BITS;
                    float2 candidate = ((threadgroup float*)cost[bank])[pred] + delta * delta;
                    best = metal::min(best, candidate);
                }
                cost[bank ^ 1u][lane] = best;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float2 finals = cost[bootstrap & 1u][lane];
            float final_cost = min(finals.x, finals.y);

            float simd_best = simd_min(final_cost);
            uint winner = first_state + (finals.x == final_cost ? 0u : 1u);
            uint simd_winner = simd_min(final_cost == simd_best ? winner : states);
            if ((lane & 31u) == 0u) {
                minima[lane >> 5] = simd_best;
                winners[lane >> 5] = ushort(simd_winner);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float best_cost = minima[0];
            uint boundary = winners[0];
            for (uint group = 1; group < threads / 32u; ++group) {
                if (minima[group] < best_cost) {
                    best_cost = minima[group];
                    boundary = winners[group];
                }
            }
            // If NaN costs leave no winning lane, keep backtrace in bounds.
            if (boundary == states) boundary = 0;
            cost[0][lane] = float2(first_state == boundary ? 0.0f : INFINITY,
                                   first_state + 1u == boundary ? 0.0f : INFINITY);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint2 trace = uint2(0);
            for (uint i = 0; i < D; ++i) {
                uint coord = D - 1u - i;
                uint bank = i & 1u;
                float x = NORMALIZE ? samples[coord] : rows[ulong(row) * D + coord];
                float2 best = float2(INFINITY);
                uint2 choice = uint2(0);
                #pragma unroll
                for (uint b = 0; b < branches; ++b) {
                    float2 delta = levels[b] - x;
                    uint pred = (b * states + first_state) >> BITS;
                    float2 candidate = ((threadgroup float*)cost[bank])[pred] + delta * delta;
                    choice = select(choice, uint2(b), candidate < best);
                    best = min(best, candidate);
                }
                cost[bank ^ 1u][lane] = best;
                trace = (trace << BITS) | choice;
                if ((coord & 7u) == 0u) {
                    uint index = (coord >> 3) * threads + lane;
                    trace_lo[index] = ushort2(trace);
                    if (BITS > 2) trace_hi[index] = ushort2(trace >> 16);
                    trace = uint2(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (lane == 0u) {
                uint state = boundary;
                for (uint group = 0; group < D / 8u; ++group) {
                    uint word = 0;
                    #pragma unroll
                    for (uint i = 0; i < 8u; ++i) {
                        word |= (state & mask) << (i * BITS);
                        uint index = group * states + state;
                        uint trace_word = ((threadgroup ushort*)trace_lo)[index];
                        if (BITS > 2) trace_word |= uint(((threadgroup ushort*)trace_hi)[index]) << 16;
                        uint choice = (trace_word >> (i * BITS)) & mask;
                        state = (choice * states + state) >> BITS;
                    }
                    #pragma unroll
                    for (uint byte = 0; byte < BITS; ++byte) {
                        output[(ulong(row) * (D / 8u) + group) * BITS + byte] = uchar(word >> (8u * byte));
                    }
                }
            }
        """,
    )


@lru_cache(maxsize=1)
def _replay_kernel():
    """Decode packed SealKV rows and apply the signed Hadamard in one pass."""

    return mx.fast.metal_kernel(
        name="gptqmodel_sealkv_replay",
        input_names=["codes", "mean", "scale", "step", "book", "signs"],
        output_names=["output"],
        header=_REPLAY_HELPERS,
        source=r"""
            threadgroup float values[M <= 256 ? 2 * M : M];
            uint row = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            ulong code_base = ulong(row) * BYTES;
            uint block = row / BLOCK_ROWS;
            ulong mean_base = ulong(block) * (M / 2u);
            float row_scale = scale[row];
            float row_step = step[block];
            float value = 0.0f;
            for (uint index = tid; index < M; index += THREADS) {
                uint symbol_index = sealkv_window<BITS, BYTES>(codes + code_base, index);
                uint packed = uint(mean[mean_base + index / 2u]);
                float level = float((packed >> (4u * (index & 1u))) & 15u) - 8.0f;
                value = (book[symbol_index] * row_scale + level * row_step) * signs[index];
                if (M > 256) values[index] = value;
            }
            if (M <= 256) {
                output[ulong(row) * M + tid] = OUT(sealkv_inverse<M>(value, tid, values));
            } else {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint width = 1u; width < M; width <<= 1u) {
                    for (uint index = tid; index < M / 2u; index += THREADS) {
                        uint base = (index / width) * (width * 2u) + index % width;
                        float left = values[base];
                        float right = values[base + width];
                        values[base] = left + right;
                        values[base + width] = left - right;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                for (uint index = tid; index < M; index += THREADS) {
                    output[ulong(row) * M + index] = OUT(values[index] * metal::rsqrt(float(M)));
                }
            }
        """,
    )


@lru_cache(maxsize=1)
def _unrotate_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_sealkv_unrotate",
        input_names=["x", "signs", "count"],
        output_names=["output"],
        header=_REPLAY_HELPERS,
        source=r"""
            uint row = threadgroup_position_in_grid.x * ROWS + simdgroup_index_in_threadgroup;
            if (row >= count[0]) return;
            uint lane = thread_index_in_simdgroup;
            ulong base = ulong(row) * M;
            float values[M / 32u];
            #pragma unroll
            for (uint i = 0; i < M / 32u; ++i) {
                values[i] = float(x[base + 32u * i + lane]);
            }
            sealkv_hadamard_registers<M>(values, lane);
            float scale = metal::rsqrt(float(M));
            #pragma unroll
            for (uint i = 0; i < M / 32u; ++i) {
                uint col = 32u * i + lane;
                output[base + col] = (values[i] * scale) * signs[col];
            }
        """,
    )


def unrotate(rows, signs):
    """Apply the inverse signed rotation from the input dtype into FP32."""
    width = rows.shape[-1]
    count = rows.size // width
    if not count:
        return mx.empty(rows.shape, dtype=mx.float32)
    if width in (32, 64, 128, 256) and mx.default_device() == mx.gpu:
        threads = _CACHE_REPLAY_ROWS * 32
        groups = (count + _CACHE_REPLAY_ROWS - 1) // _CACHE_REPLAY_ROWS
        return _unrotate_kernel()(
            inputs=[rows, signs, mx.array([count], dtype=mx.uint32)],
            template=[("M", width), ("ROWS", _CACHE_REPLAY_ROWS)],
            grid=(groups * threads, 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[rows.shape],
            output_dtypes=[mx.float32],
        )[0]
    hadamard = llvq_rotate_mlx(
        rows.astype(mx.float32).reshape(count, width), mx.ones_like(signs), width=width, blocks=1,
    )
    return hadamard.reshape(rows.shape) * signs


@lru_cache(maxsize=1)
def _center_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_sealkv_center",
        input_names=["rotated", "mean"],
        output_names=["residual", "packed", "step"],
        source=r"""
            #pragma clang fp contract(off)
            uint block = threadgroup_position_in_grid.x;
            uint col = thread_position_in_threadgroup.x;
            uint group = simdgroup_index_in_threadgroup;
            threadgroup float maxima[D / 32u];
            float m = mean[ulong(block) * D + col];
            float maximum = simd_max(metal::abs(m));
            if (D > 32) {
                if ((col & 31u) == 0u) maxima[group] = maximum;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                maximum = maxima[0];
                #pragma unroll
                for (uint i = 1u; i < D / 32u; ++i) maximum = metal::max(maximum, maxima[i]);
            }
            bfloat16_t step_bf16 = bfloat16_t(maximum / 7.0f);
            if (maximum > 0.0f && as_type<ushort>(step_bf16) == ushort(0)) {
                step_bf16 = as_type<bfloat16_t>(ushort(1));
            }
            float scale = float(step_bf16);
            float ratio = scale == 0.0f ? 0.0f : metal::rint(m / scale);
            int level = int(metal::clamp(ratio, -8.0f, 7.0f)) + 8;
            int other = simd_shuffle_xor(level, 1u);
            if ((col & 1u) == 0u) {
                packed[ulong(block) * (D / 2u) + (col >> 1)] = uchar(level | (other << 4));
            }
            if (col == 0u) step[block] = step_bf16;
            float offset = float(level - 8) * scale;
            ulong row = ulong(block) * 16u * D + col;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                residual[row + i * D] = rotated[row + i * D] - offset;
            }
        """,
    )


def center(rotated):
    """Center rotated keys or values using the packed block mean."""
    mean = rotated.mean(axis=-2, keepdims=True)
    width = rotated.shape[-1]
    if mean.size and rotated.shape[-2] == 16 and width in (32, 64, 128, 256) and mx.default_device() == mx.gpu:
        return _center_kernel()(
            inputs=[rotated, mean],
            template=[("D", width)],
            grid=(mean.size, 1, 1),
            threadgroup=(width, 1, 1),
            output_shapes=[rotated.shape, (*mean.shape[:-1], width // 2), (*mean.shape[:-1], 1)],
            output_dtypes=[mx.float32, mx.uint8, mx.bfloat16],
        )
    amax = mx.abs(mean).max(axis=-1, keepdims=True)
    step = (amax / 7.0).astype(mx.bfloat16)
    min_step = mx.array(2.0 ** -133, dtype=mx.bfloat16)
    step = mx.where((amax > 0) & (step.astype(mx.float32) == 0), min_step, step)
    step_f32 = step.astype(mx.float32)
    denominator = mx.where(step_f32 == 0, 1.0, step_f32)
    levels = mx.where(
        step_f32 == 0,
        0,
        mx.clip(mx.round(mean / denominator), -8, 7),
    ).astype(mx.int32)
    residual = rotated - levels.astype(mx.float32) * step_f32
    return residual, _pack_codes(levels + 8, 4), step


@lru_cache(maxsize=_REPLAY_SPANS)
def _cache_replay_kernel(spans):
    fields = ("codes", "mean", "scale", "step")
    reads = "\n".join(
        f"""
            case {index}u: {{
                float scale = float(scale{index}[packed_row]);
                float step = float(step{index}[record]);
                #pragma unroll
                for (uint i = 0; i < M / 32u; ++i) {{
                    uint col = 32u * i + lane;
                    uint symbol = sealkv_window<BITS, bytes>(codes{index} + packed_row * bytes, col);
                    uint packed = mean{index}[record * (M / 2u) + col / 2u];
                    float level = float((packed >> (4u * (col & 1u))) & 15u) - 8.0f;
                    values[i] = (book[symbol] * scale + level * step) * signs[col];
                }}
                break;
            }}
        """
        for index in range(spans)
    )
    return mx.fast.metal_kernel(
        name=f"gptqmodel_sealkv_cache_replay_{spans}",
        input_names=[
            "sink", "tail", "layout", "book", "signs",
            *(f"{field}{index}" for index in range(spans) for field in fields),
        ],
        output_names=["output"],
        header=_REPLAY_HELPERS,
        source=r"""
            uint token = threadgroup_position_in_grid.x * ROWS + simdgroup_index_in_threadgroup;
            uint head = threadgroup_position_in_grid.y;
            uint lane = thread_index_in_simdgroup;
            uint front = layout[0];
            uint back = layout[1];
            uint blocks = layout[SPANS + 1];
            uint context = front + 16u * blocks + back;
            if (token >= context) return;
            ulong dst = (ulong(head) * context + token) * M;
            if (token < front) {
                ulong src = (ulong(head) * front + token) * M;
                #pragma unroll
                for (uint col = lane; col < M; col += 32u) output[dst + col] = sink[src + col];
                return;
            }
            token -= front;
            if (token >= 16u * blocks) {
                ulong src = (ulong(head) * back + token - 16u * blocks) * M;
                #pragma unroll
                for (uint col = lane; col < M; col += 32u) output[dst + col] = tail[src + col];
                return;
            }

            uint block = token >> 4;
            uint span = 0;
            uint start = 0;
            #pragma unroll
            for (uint i = 0; i + 1u < SPANS; ++i) {
                if (block >= layout[i + 2u]) {
                    span = i + 1u;
                    start = layout[i + 2u];
                }
            }
            ulong record = ulong(head) * (layout[span + 2u] - start) + block - start;
            ulong packed_row = record * 16u + (token & 15u);
            constexpr uint bytes = M * BITS / 8u;
            float values[M / 32u];
            switch (span) {
                READ_SPAN
                default: return;
            }
            // Keep one row in a SIMD group. The first five stages shuffle
            // within a slice, and the remaining stages combine registers.
            sealkv_hadamard_registers<M>(values, lane);
            float output_scale = metal::rsqrt(float(M));
            #pragma unroll
            for (uint i = 0; i < M / 32u; ++i) {
                output[dst + 32u * i + lane] = OUT(values[i] * output_scale);
            }
        """.replace("READ_SPAN", reads),
    )


def replay_cache(chunks, book, signs, key_bits, value_bits):
    """Replay packed spans directly into the dense tensors consumed by MLX attention."""
    sink, *spans, tail = chunks
    block_ends = []
    blocks = 0
    for span in spans:
        blocks += span["k_codes"].shape[-3]
        block_ends.append(blocks)
    front, back = sink["k"].shape[-2], tail["k"].shape[-2]
    layout = mx.array([front, back, *block_ends], dtype=mx.uint32)
    batch, heads, _, width = sink["k"].shape
    context = front + 16 * blocks + back
    kernel = _cache_replay_kernel(len(spans))
    threads = _CACHE_REPLAY_ROWS * 32
    groups = (context + _CACHE_REPLAY_ROWS - 1) // _CACHE_REPLAY_ROWS
    return tuple(
        kernel(
            inputs=[
                sink[name], tail[name], layout, book, signs,
                *(span[f"{name}_{field}"] for span in spans for field in ("codes", "mean", "scale", "step")),
            ],
            template=[
                ("M", width), ("BITS", bits), ("SPANS", len(spans)),
                ("ROWS", _CACHE_REPLAY_ROWS), ("OUT", sink[name].dtype),
            ],
            grid=(groups * threads, batch * heads, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(batch, heads, context, width)],
            output_dtypes=[sink[name].dtype],
        )[0]
        for name, bits in (("k", key_bits), ("v", value_bits))
    )


def _replay_fused(codes, mean, scale, step, book, signs, bits, dtype):
    width = signs.shape[-1]
    nbytes = codes.shape[-1]
    rows = codes.size // nbytes
    if not rows:
        return mx.empty((*codes.shape[:-1], width), dtype=dtype)
    flat_codes = mx.contiguous(codes.reshape(rows, nbytes))
    block_rows = 1
    if (
        codes.ndim >= 2
        and mean.shape == (*codes.shape[:-2], 1, width // 2)
        and step.shape == (*codes.shape[:-2], 1, 1)
    ):
        block_rows = codes.shape[-2]
    else:
        mean = mx.broadcast_to(mean, (*codes.shape[:-1], width // 2))
        step = mx.broadcast_to(step, (*codes.shape[:-1], 1))
    flat_mean = mx.contiguous(mean.reshape(rows // block_rows, width // 2))
    flat_scale = mx.contiguous(
        mx.broadcast_to(scale, (*codes.shape[:-1], 1)).reshape(rows)
    )
    flat_step = mx.contiguous(step.reshape(rows // block_rows))
    threads = min(width, _REPLAY_THREADS)
    decoded = _replay_kernel()(
        inputs=[flat_codes, flat_mean, flat_scale, flat_step, book, signs],
        template=[
            ("M", int(width)),
            ("BITS", int(bits)),
            ("BYTES", int(nbytes)),
            ("BLOCK_ROWS", int(block_rows)),
            ("THREADS", threads),
            ("OUT", dtype),
        ],
        grid=(rows * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[dtype],
    )[0]
    return decoded.reshape(*codes.shape[:-1], width)


def _unpack_symbols(codes, bits, width):
    nbytes = codes.shape[-1]
    values = []
    for position in range(width):
        bit = position * bits
        byte = bit // 8
        shift = bit % 8
        window = mx.take(codes, byte, axis=-1).astype(mx.int32)
        window = window | (mx.take(codes, (byte + 1) % nbytes, axis=-1).astype(mx.int32) << 8)
        window = window | (mx.take(codes, (byte + 2) % nbytes, axis=-1).astype(mx.int32) << 16)
        values.append((window >> shift) & ((1 << bits) - 1))
    return mx.stack(values, axis=-1)


def _window_codes(codes, bits, width):
    symbols = _unpack_symbols(codes, bits, width)
    index = symbols
    for offset in range(1, (10 + bits - 1) // bits):
        index = index | (mx.roll(symbols, -offset, axis=-1) << (offset * bits))
    return index


def encode(rows, bits, book, *, rho=None):
    """Encode FP32 rows, normalizing residuals when a row scale is supplied."""

    if bits not in (2, 3, 4):
        raise ValueError("SealKV MLX encode supports 2, 3 or 4 bits")
    if rows.ndim < 2:
        raise ValueError("SealKV MLX encode requires rank-2 or higher rows")
    width = rows.shape[-1]
    if width < 8 or width > 256 or width.bit_count() != 1:
        raise ValueError("SealKV MLX encode requires a power-of-two width in [8, 256]")
    if book.shape != (1024,):
        raise ValueError("SealKV MLX encode requires a 1024-entry codebook")
    if rho is not None and rho.shape != (*rows.shape[:-1], 1):
        raise ValueError("SealKV MLX encode requires one normalization scale per row")

    packed_shape = (*rows.shape[:-1], width * bits // 8)
    if not rows.size:
        return mx.empty(packed_shape, dtype=mx.uint8)
    flat = rows.reshape(-1, width).astype(mx.float32)
    if mx.default_device() == mx.gpu:
        threads = 1 << (9 - bits)
        packed = _encode_kernel()(
            inputs=[flat, book.astype(mx.float32), book if rho is None else rho.astype(mx.float32)],
            template=[("D", int(width)), ("BITS", int(bits)), ("NORMALIZE", rho is not None)],
            grid=(flat.shape[0] * threads, 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[packed_shape],
            output_dtypes=[mx.uint8],
        )[0]
        return packed
    if rho is not None:
        flat = 2.0 * flat / rho.reshape(-1, 1)
    return _encode_reference(flat, bits, book).reshape(packed_shape)


def _encode_reference(flat, bits, book):
    width = flat.shape[-1]
    rows_count = flat.shape[0]
    states = 1 << (10 - bits)
    branches = 1 << bits
    reversed_rows = flat[..., ::-1]

    errors = mx.zeros((rows_count, states), dtype=mx.float32)
    for index in range(10 // bits + 1):
        value = reversed_rows[:, width - (10 // bits + 1) + index]
        delta = book[None, :] - value[:, None]
        costs = mx.repeat(errors, branches, axis=1) + delta * delta
        errors = costs.reshape(rows_count, branches, states).min(axis=1)
    boundary = errors.argmin(axis=1)
    errors = mx.where(
        mx.arange(states)[None, :] == boundary[:, None],
        0.0,
        float("inf"),
    )

    back = []
    for index in range(width):
        value = reversed_rows[:, index]
        delta = book[None, :] - value[:, None]
        costs = mx.repeat(errors, branches, axis=1) + delta * delta
        transitions = costs.reshape(rows_count, branches, states)
        errors = transitions.min(axis=1)
        back.append(transitions.argmin(axis=1).astype(mx.uint8))

    state = boundary
    symbols = []
    for choice in reversed(back):
        symbols.append(state & (branches - 1))
        transition = mx.take_along_axis(
            choice, state[:, None], axis=1,
        ).reshape(-1).astype(mx.int32) * states + state
        state = transition >> bits
    symbols = mx.stack(symbols, axis=-1)
    return _pack_codes(symbols, bits)


def replay(codes, mean, scale, step, book, signs, *, bits, dtype=mx.float32):
    """Decode packed SealKV rows back to the requested MLX dtype."""

    if bits not in (2, 3, 4):
        raise ValueError("SealKV MLX replay supports 2, 3 or 4 bits")
    width = signs.shape[-1]
    if width <= 8192:
        return _replay_fused(codes, mean, scale, step, book, signs, bits, dtype)
    symbols = _window_codes(codes, bits, width)
    levels = []
    for position in range(width):
        packed = mx.take(mean, position // 2, axis=-1).astype(mx.int32)
        levels.append(((packed >> (4 * (position % 2))) & 15) - 8)
    levels = mx.stack(levels, axis=-1)
    rotated = book[symbols & 1023] * scale + levels * step
    flat = rotated.reshape(-1, width)
    decoded = llvq_rotate_mlx(flat, signs, width=width, blocks=1)
    return decoded.reshape(*codes.shape[:-1], width).astype(dtype)


_TORCH_TO_MLX = {
    "float16": mx.float16,
    "bfloat16": mx.bfloat16,
    "float32": mx.float32,
}


def encode_torch(rows, bits, book):
    """Torch-facing SealKV encoder backed by MLX/Metal."""

    from gptqmodel_torch.mlx_bridge import to_mx_many

    (rows_mx, book_mx), _backing = to_mx_many((rows, book.detach().float()))
    result = encode(rows_mx, bits, book_mx)
    mx.eval(result)
    from gptqmodel_torch.linalg._bridge import move_to_torch

    return move_to_torch(result, device=rows.device)


def replay_torch(chunk, name, bits, book, signs, dtype):
    """Torch-facing SealKV replay backed by MLX/Metal."""

    from gptqmodel_torch.mlx_bridge import to_mx_many

    codes = chunk[name + "_codes"]
    arrays, _backing = to_mx_many(
        (
            codes,
            chunk[name + "_mean"],
            chunk[name + "_scale"].detach().float(),
            chunk[name + "_step"].detach().float(),
            book.detach().float(),
            signs.detach().float(),
        )
    )
    result = replay(
        *arrays,
        bits=bits,
        dtype=_TORCH_TO_MLX[str(dtype).removeprefix("torch.")],
    )
    mx.eval(result)
    from gptqmodel_torch.linalg._bridge import move_to_torch

    return move_to_torch(result, device=codes.device)


__all__ = ["encode", "encode_torch", "replay", "replay_torch"]
