# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Single-token Metal attention over SealKV packed cache records."""

from functools import lru_cache

import mlx.core as mx

from .sealkv_mlx import _REPLAY_HELPERS


_TILE = 64
_SIMDS = 8


@lru_cache(maxsize=1)
def _packed_tile_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_sealkv_packed_tile",
        input_names=[
            "q", "book", "signs", "tokens", "softmax_scale",
            "kc", "km", "ks", "kt", "vc", "vm", "vs", "vt",
        ],
        output_names=["partial", "lse"],
        header=_REPLAY_HELPERS + r"""
            template <typename T, uint BITS>
            inline void seal_row(
                const device uchar* codes, const device uchar* mean, const device float* book,
                const device float* signs, float scale, float step, uint lane, thread float* row
            ) {
                constexpr uint bytes = (128u * BITS) / 8u;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    uint col = i * 32u + lane;
                    uint symbol = sealkv_window<BITS, bytes>(codes, col);
                    uint packed = mean[col >> 1];
                    float level = float((packed >> (4u * (col & 1u))) & 15u) - 8.0f;
                    row[i] = (book[symbol] * scale + level * step) * signs[col];
                }
                sealkv_hadamard_registers<128>(row, lane);
                float inv_root = metal::rsqrt(128.0f);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) row[i] = float(T(row[i] * inv_root));
            }
        """,
        source=r"""
            uint tile = threadgroup_position_in_grid.x;
            uint head = threadgroup_position_in_grid.y;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = thread_index_in_simdgroup;
            uint simd = simdgroup_index_in_threadgroup;
            uint length = tokens[0];
            uint splits = (length + TILE - 1u) / TILE;
            threadgroup T values[TILE][128];
            threadgroup float weights[GROUP][TILE];
            threadgroup float normalizer[GROUP];
            float query[GROUP][4];
            #pragma unroll
            for (uint g = 0u; g < GROUP; ++g) {
                ulong base = (ulong(head) * GROUP + g) * 128u;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) query[g][i] = float(q[base + i * 32u + lane]);
            }

            for (uint local = simd; local < TILE; local += SIMDS) {
                uint token = tile * TILE + local;
                if (token >= length) {
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) values[local][i * 32u + lane] = T(0.0f);
                    if (lane == 0u) {
                        #pragma unroll
                        for (uint g = 0u; g < GROUP; ++g) weights[g][local] = -INFINITY;
                    }
                    continue;
                }
                ulong row = ulong(head) * length + token;
                ulong block = row >> 4;
                float key[4], value[4];
                seal_row<T, KB>(kc + row * (16u * KB), km + block * 64u, book, signs,
                    float(ks[row]), float(kt[block]), lane, key);
                seal_row<T, 2>(vc + row * 32u, vm + block * 64u, book, signs,
                    float(vs[row]), float(vt[block]), lane, value);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) values[local][i * 32u + lane] = T(value[i]);
                #pragma unroll
                for (uint g = 0u; g < GROUP; ++g) {
                    float score = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) score = metal::fma(query[g][i], key[i], score);
                    score = simd_sum(score) * softmax_scale[0];
                    if (lane == 0u) weights[g][local] = score;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd < GROUP) {
                float a = weights[simd][lane];
                float b = weights[simd][lane + 32u];
                float peak = simd_max(metal::max(a, b));
                a = metal::fast::exp(a - peak);
                b = metal::fast::exp(b - peak);
                float sum = simd_sum(a + b);
                weights[simd][lane] = a;
                weights[simd][lane + 32u] = b;
                if (lane == 0u) {
                    normalizer[simd] = 1.0f / sum;
                    lse[(ulong(head) * GROUP + simd) * splits + tile] = peak + metal::log(sum);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < GROUP * 128u; i += SIMDS * 32u) {
                uint g = i / 128u;
                uint col = i & 127u;
                float sum = 0.0f;
                for (uint token = 0u; token < TILE; ++token) {
                    sum = metal::fma(weights[g][token], float(values[token][col]), sum);
                }
                partial[((ulong(head) * GROUP + g) * splits + tile) * 128u + col] = sum * normalizer[g];
            }
        """,
    )


def packed_attention(query, chunks, book, signs, key_bits, scale):
    """Attend to packed 128-wide rows and the dense protected regions."""
    batch, qheads, _, width = query.shape
    sink, *spans, tail = chunks
    heads = sink["k"].shape[1]
    group = qheads // heads
    scale_input = mx.array([scale], dtype=mx.float32)
    kernel = _packed_tile_kernel()
    outputs, normalizers = [], []
    for span in spans:
        tokens = span["k_codes"].shape[-3] * 16
        splits = (tokens + _TILE - 1) // _TILE
        output, lse = kernel(
            inputs=[
                query, book, signs, mx.array([tokens], dtype=mx.uint32), scale_input,
                *(span[f"{name}_{field}"] for name in ("k", "v") for field in ("codes", "mean", "scale", "step")),
            ],
            template=[("KB", key_bits), ("T", query.dtype), ("GROUP", group), ("TILE", _TILE), ("SIMDS", _SIMDS)],
            grid=(splits * _SIMDS * 32, batch * heads, 1),
            threadgroup=(_SIMDS * 32, 1, 1),
            output_shapes=[(batch, qheads, splits, width), (batch, qheads, splits)],
            output_dtypes=[mx.float32, mx.float32],
        )
        outputs.append(output)
        normalizers.append(lse)

    key = mx.concatenate((sink["k"], tail["k"]), axis=-2).astype(mx.float32)
    value = mx.concatenate((sink["v"], tail["v"]), axis=-2).astype(mx.float32)
    grouped_query = query.reshape(batch, heads, group, width).astype(mx.float32)
    scores = (grouped_query @ key.swapaxes(-1, -2)) * scale
    dense = mx.softmax(scores, axis=-1) @ value
    outputs.append(dense.reshape(batch, qheads, 1, width))
    normalizers.append(mx.logsumexp(scores, axis=-1).reshape(batch, qheads, 1))
    weights = mx.softmax(mx.concatenate(normalizers, axis=-1), axis=-1)
    return (weights[..., None, :] @ mx.concatenate(outputs, axis=-2)).astype(query.dtype)
