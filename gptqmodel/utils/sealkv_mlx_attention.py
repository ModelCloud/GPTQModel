# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Single-token Metal attention over SealKV packed cache records."""

from functools import lru_cache
from struct import pack, unpack

import mlx.core as mx

from ..quantization.mlx_llvq import llvq_rotate_mlx
from .sealkv_mlx import _REPLAY_HELPERS, unrotate


_SCALAR_TILE = 48
_MATRIX_TILE_K2_32K = 96
_MATRIX_TILE_K3_32K = 96
_MATRIX_TILE_LONG = 96
_SIMDS = 8
# The tested 32K regime includes a 128-token sink and a 256-token tail.
_MATRIX_MIN_PACKED_TOKENS = 32768 - 384


def _packed_tile_mode(dtype, group, tokens, key_bits):
    """Select the packed-attention tile from its staged-value representation."""
    matrix = dtype == mx.bfloat16 and group == 4 and tokens >= _MATRIX_MIN_PACKED_TOKENS
    if not matrix:
        return False, _SCALAR_TILE
    if tokens < 65536 - 384:
        return True, _MATRIX_TILE_K2_32K if key_bits == 2 else _MATRIX_TILE_K3_32K
    return True, _MATRIX_TILE_LONG


@lru_cache(maxsize=16)
def _packed_tile_kernel(matrix, storage_tile):
    if matrix:
        geometry_inputs = []
        geometry = r"""
            uint packed_length = uint(kc_shape[2]) * 16u;
            uint sink_length = PROTECTED ? uint(sk_shape[2]) : 0u;
            uint tail_length = PROTECTED ? uint(tk_shape[2]) : 0u;
            float scale = as_type<float>(uint(SCALE_BITS));
        """
    else:
        geometry_inputs = ["lengths", "softmax_scale"]
        geometry = r"""
            uint packed_length = lengths[0];
            uint sink_length = lengths[1];
            uint tail_length = lengths[2];
            float scale = softmax_scale[0];
        """
    return mx.fast.metal_kernel(
        name=f"gptqmodel_sealkv_packed_accumulate_tile_v22_{int(matrix)}_{storage_tile}",
        input_names=[
            "q", "book", "signs", *geometry_inputs,
            "kc", "km", "ks", "kt", "vc", "vm", "vs", "vt",
            "sk", "sv", "tk", "tv",
        ],
        output_names=["partial", "lse"],
        header="#include <metal_simdgroup_matrix>\n" + _REPLAY_HELPERS + r"""
            template <uint BITS>
            inline void seal_row(
                const device uchar* codes, const device uchar* mean, const device float* book,
                float scale, float step, uint lane, thread float* row
            ) {
                constexpr uint bytes = (128u * BITS) / 8u;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    uint col = i * 32u + lane;
                    uint symbol = sealkv_window<BITS, bytes>(codes, col);
                    uint packed = mean[col >> 1];
                    float level = float((packed >> (4u * (col & 1u))) & 15u) - 8.0f;
                    row[i] = book[symbol] * scale + level * step;
                }
            }

            template <typename T>
            inline ushort sealkv_value_bits(float value) {
                if (sizeof(T) == 2) return as_type<ushort>(T(value));
                return as_type<ushort>(bfloat16_t(value));
            }

            template <typename T>
            inline float sealkv_value_load(ushort value) {
                if (sizeof(T) == 2) return float(as_type<T>(value));
                return float(as_type<bfloat16_t>(value));
            }

        """,
        source=r"""
            uint tile = threadgroup_position_in_grid.x;
            uint head = threadgroup_position_in_grid.y;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = thread_index_in_simdgroup;
            uint simd = simdgroup_index_in_threadgroup;
            GEOMETRY
            uint sink_tiles = (sink_length + TILE - 1u) / TILE;
            uint tail_tiles = (tail_length + TILE - 1u) / TILE;
            uint packed_start = sink_tiles + tail_tiles;
            uint splits = packed_start + (packed_length + TILE - 1u) / TILE;
            threadgroup ushort values_half[VALUES_HALF_SIZE];
            threadgroup float values_float[VALUES_FLOAT_SIZE];
            threadgroup float weights[
                (MATRIX && KB == 2) ? GROUP : (MATRIX ? 8 : GROUP)
            ][TILE];
            threadgroup float tile_peaks[GROUP];
            threadgroup float normalizer[GROUP];
            float query[GROUP][4];
            #pragma unroll
            for (uint g = 0u; g < GROUP; ++g) {
                ulong base = (ulong(head) * GROUP + g) * 128u;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) query[g][i] = float(q[base + i * 32u + lane]) * scale;
            }

            bool in_sink = tile < sink_tiles;
            bool in_tail = !in_sink && tile < packed_start;
            uint position = in_sink ? tile : (in_tail ? tile - sink_tiles : tile - packed_start);
            uint length = in_sink ? sink_length : (in_tail ? tail_length : packed_length);
            for (uint local = simd; local < TILE; local += SIMDS) {
                uint token = position * TILE + local;
                if (token >= length) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        if (MATRIX) values_half[local * 128u + i * 32u + lane] = 0u;
                        else values_float[local * 128u + i * 32u + lane] = 0.0f;
                    }
                    if (lane == 0u) {
                        #pragma unroll
                        for (uint g = 0u; g < GROUP; ++g) weights[g][local] = -INFINITY;
                    }
                    continue;
                }
                ulong row = ulong(head) * length + token;
                float key[4], value[4];
                if (in_sink || in_tail) {
                    const device T* dense_k = in_sink ? sk : tk;
                    const device T* dense_v = in_sink ? sv : tv;
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        ulong at = row * 128u + i * 32u + lane;
                        key[i] = float(dense_k[at]);
                        value[i] = float(dense_v[at]);
                    }
                    sealkv_hadamard_registers<128>(key, lane);
                    sealkv_hadamard_registers<128>(value, lane);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        float factor = metal::rsqrt(128.0f) * signs[i * 32u + lane];
                        key[i] *= factor;
                        value[i] *= factor;
                    }
                } else {
                    ulong block = row >> 4;
                    seal_row<KB>(kc + row * (16u * KB), km + block * 64u, book,
                        float(ks[row]), float(kt[block]), lane, key);
                    seal_row<2>(vc + row * 32u, vm + block * 64u, book,
                        float(vs[row]), float(vt[block]), lane, value);
                }
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    if (MATRIX) {
                        values_half[local * 128u + i * 32u + lane] = sealkv_value_bits<T>(value[i]);
                    }
                    else values_float[local * 128u + i * 32u + lane] = value[i];
                }
                float scores[GROUP];
                #pragma unroll
                for (uint g = 0u; g < GROUP; ++g) {
                    scores[g] = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) scores[g] = metal::fma(query[g][i], key[i], scores[g]);
                }
                #pragma unroll
                for (uint width = 1u; width < 32u; width <<= 1u) {
                    #pragma unroll
                    for (uint g = 0u; g < GROUP; ++g) {
                        scores[g] += simd_shuffle_xor(scores[g], width);
                    }
                }
                if (lane == 0u) {
                    #pragma unroll
                    for (uint g = 0u; g < GROUP; ++g) weights[g][local] = scores[g];
                }
            }
            if (MATRIX && KB != 2) {
                for (uint i = tid; i < (8u - GROUP) * TILE; i += SIMDS * 32u) {
                    weights[GROUP + i / TILE][i % TILE] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd < GROUP) {
                constexpr uint stripes = (TILE + 31u) / 32u;
                float scores[stripes];
                float local_max = -INFINITY;
                #pragma unroll
                for (uint i = 0u; i < stripes; ++i) {
                    uint at = lane + i * 32u;
                    scores[i] = at < TILE ? weights[simd][at] : -INFINITY;
                    local_max = metal::max(local_max, scores[i]);
                }
                float peak = simd_max(local_max);
                float local_sum = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < stripes; ++i) {
                    uint at = lane + i * 32u;
                    float p = metal::fast::exp(scores[i] - peak);
                    if (at < TILE) weights[simd][at] = p;
                    local_sum += p;
                }
                float sum = simd_sum(local_sum);
                if (lane == 0u) {
                    normalizer[simd] = MATRIX ? sum : 1.0f / sum;
                    if (MATRIX) tile_peaks[simd] = peak;
                    else lse[(ulong(head) * GROUP + simd) * splits + tile] = peak + metal::log(sum);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (MATRIX) {
                constexpr uint fragments = 128u / (SIMDS * 8u);
                simdgroup_float8x8 sums[fragments];
                #pragma unroll
                for (uint f = 0u; f < fragments; ++f) {
                    sums[f] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
                #pragma unroll
                for (uint token = 0u; token < TILE; token += 8u) {
                    simdgroup_float8x8 p;
                    uint quadrant = lane / 4u;
                    uint matrix_row = (quadrant & 4u) + (lane / 2u) % 4u;
                    uint matrix_col = (quadrant & 2u) * 2u + (lane & 1u) * 2u;
                    p.thread_elements()[0] = MATRIX && KB == 2 && matrix_row >= GROUP
                        ? 0.0f : weights[matrix_row][token + matrix_col];
                    p.thread_elements()[1] = MATRIX && KB == 2 && matrix_row >= GROUP
                        ? 0.0f : weights[matrix_row][token + matrix_col + 1u];
                    #pragma unroll
                    for (uint f = 0u; f < fragments; ++f) {
                        simdgroup_float8x8 v;
                        uint col = (simd * fragments + f) * 8u + matrix_col;
                        v.thread_elements()[0] = sealkv_value_load<T>(
                            values_half[(token + matrix_row) * 128u + col]
                        );
                        v.thread_elements()[1] = sealkv_value_load<T>(
                            values_half[(token + matrix_row) * 128u + col + 1u]
                        );
                        simdgroup_multiply_accumulate(sums[f], p, v, sums[f]);
                    }
                }
                // Two adjacent columns of one 8x8 output row per lane.
                uint quadrant = lane / 4u;
                uint g = (quadrant & 4u) + (lane / 2u) % 4u;
                uint col = (quadrant & 2u) * 2u + (lane & 1u) * 2u;
                if (g < GROUP) {
                    ulong row = (ulong(head) * GROUP + g) * splits + tile;
                    float inverse = 1.0f / normalizer[g];
                    #pragma unroll
                    for (uint f = 0u; f < fragments; ++f) {
                        ulong at = row * 128u + (simd * fragments + f) * 8u + col;
                        partial[at] = sums[f].thread_elements()[0] * inverse;
                        partial[at + 1u] = sums[f].thread_elements()[1] * inverse;
                    }
                    if (col == 0u && simd == 0u) lse[row] = tile_peaks[g] + metal::log(normalizer[g]);
                }
            } else {
                for (uint i = tid; i < GROUP * 128u; i += SIMDS * 32u) {
                    uint g = i / 128u;
                    uint col = i & 127u;
                    float sum = 0.0f;
                    for (uint token = 0u; token < TILE; ++token) {
                        sum = metal::fma(weights[g][token], values_float[token * 128u + col], sum);
                    }
                    ulong row = (ulong(head) * GROUP + g) * splits + tile;
                    partial[row * 128u + col] = sum * normalizer[g];
                }
            }
        """.replace("GEOMETRY", geometry)
        .replace("MATRIX", "true" if matrix else "false")
        .replace("VALUES_HALF_SIZE", str(storage_tile * 128 if matrix else 1))
        .replace("VALUES_FLOAT_SIZE", str(1 if matrix else _SCALAR_TILE * 128)),
    )


def packed_attention(query, chunks, book, signs, key_bits, scale):
    """Compute attention in the SealKV basis and rotate the merged result."""
    batch, qheads, _, width = query.shape
    sink, *spans, tail = chunks
    heads = sink["k"].shape[1]
    group = qheads // heads
    q = unrotate(query, signs)
    scale_input = None
    outputs, normalizers = [], []
    for index, span in enumerate(spans):
        tokens = span["k_codes"].shape[-3] * 16
        # Include each dense region once, including with fragmented packed histories.
        lengths = (tokens, sink["k"].shape[-2], tail["k"].shape[-2]) if index == 0 else (tokens, 0, 0)
        # Both rotated protected values and reconstructed packed values can
        # exceed FP16 range. Only the scalar tile keeps those values in FP32.
        matrix, tile = _packed_tile_mode(query.dtype, group, tokens, key_bits)
        splits = sum((length + tile - 1) // tile for length in lengths)
        if matrix:
            geometry_inputs = []
            scale_bits = unpack("<i", pack("<f", scale))[0]
            geometry_templates = [("PROTECTED", index == 0), ("SCALE_BITS", scale_bits)]
        else:
            if scale_input is None:
                scale_input = mx.array([scale], dtype=mx.float32)
            geometry_inputs = [mx.array(lengths, dtype=mx.uint32), scale_input]
            geometry_templates = []
        output, lse = _packed_tile_kernel(matrix, tile)(
            inputs=[
                q, book, signs, *geometry_inputs,
                *(span[f"{name}_{field}"] for name in ("k", "v") for field in ("codes", "mean", "scale", "step")),
                sink["k"], sink["v"], tail["k"], tail["v"],
            ],
            template=[
                ("KB", key_bits), ("T", query.dtype), ("GROUP", group),
                ("TILE", tile), ("SIMDS", _SIMDS), *geometry_templates,
            ],
            grid=(splits * _SIMDS * 32, batch * heads, 1),
            threadgroup=(_SIMDS * 32, 1, 1),
            output_shapes=[(batch, qheads, splits, width), (batch, qheads, splits)],
            output_dtypes=[mx.float32, mx.float32],
        )
        outputs.append(output)
        normalizers.append(lse)

    if len(outputs) == 1:
        result = mx.softmax(normalizers[0], axis=-1)[..., None, :] @ outputs[0]
    else:
        weights = mx.softmax(mx.concatenate(normalizers, axis=-1), axis=-1)
        start = outputs[0].shape[-2]
        result = weights[..., None, :start] @ outputs[0]
        for output in outputs[1:]:
            stop = start + output.shape[-2]
            result = result + (weights[..., None, start:stop] @ output)
            start = stop
    restored = llvq_rotate_mlx(result.reshape(-1, width), signs, width=width, blocks=1)
    return restored.reshape(query.shape).astype(query.dtype)
