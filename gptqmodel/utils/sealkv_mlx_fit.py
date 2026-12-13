# SPDX-License-Identifier: Apache-2.0
"""Batched 16-token value-contrast eigenspace and scale solve on Metal."""

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _basis_kernel():
    return mx.fast.metal_kernel(
        name="sealkv_contrast_jacobi",
        input_names=["gram"],
        output_names=["basis"],
        header=r"""
            // Slots 1,3,...,15,14,12,...,2 form a ring; slot 0 is fixed.
            inline uint rotate_slot(uint slot) {
                if (slot == 0)
                    return 0;
                if (slot == 2)
                    return 1;
                if (slot == 15)
                    return 14;
                return (slot & 1u) ? slot + 2u : slot - 2u;
            }
        """,
        source=r"""
            // One SIMD group per block. The lower half holds matrix columns,
            // the upper half holds the matching eigenvector columns.
            uint block = threadgroup_position_in_grid.x;
            uint lane = thread_position_in_threadgroup.x;
            uint col = lane & 15u;
            float a[16];
            #pragma unroll
            for (uint r = 0; r < 16; ++r)
                a[r] = lane < 16 ? gram[block * 256 + r * 16 + col] : float(r == col);

            // Round-robin Jacobi: pair adjacent slots, then rotate all slots
            // except slot zero. All 120 distinct pairs meet once per sweep.
            uint src = rotate_slot(col);
            for (uint sweep = 0; sweep < 8; ++sweep) {
                float largest = 0.0f;
                float diagonal = abs(simd_shuffle(a[col], ushort(col)));
                for (uint round = 0; round < 15; ++round) {
                    uint p = col & ~1u;
                    float app = simd_shuffle(a[p], ushort(p));
                    float aqq = simd_shuffle(a[p + 1], ushort(p + 1));
                    float apq = simd_shuffle(a[p], ushort(p + 1));
                    largest = max(largest, abs(apq));
                    float halfgap = (aqq - app) * 0.5f;
                    float mag = max(abs(halfgap), abs(apq));
                    float h = halfgap / (mag > 0 ? mag : 1.0f);
                    float b = apq / (mag > 0 ? mag : 1.0f);
                    float denom = abs(h) + sqrt(h * h + b * b);
                    float t = denom > 0 ? copysign(1.0f, h) * b / denom : 0.0f;
                    float c = rsqrt(1.0f + t * t), s = t * c;
            #pragma unroll
                    for (uint r = 0; r < 16; ++r) {
                        float other = simd_shuffle_xor(a[r], 1);
                        a[r] = c * a[r] + ((col & 1u) ? s : -s) * other;
                    }
                    float next[16];
            #pragma unroll
                    for (uint r = 0; r < 16; ++r) {
                        uint row = lane < 16 ? rotate_slot(r) : r;
                        float rc = simd_shuffle(c, ushort(row)), rs = simd_shuffle(s, ushort(row));
                        float val =
                            lane < 16 ? rc * a[row] + ((row & 1u) ? rs : -rs) * a[row ^ 1u] : a[row];
                        next[r] = simd_shuffle(val, ushort((lane & 16u) + src));
                    }
            #pragma unroll
                    for (uint r = 0; r < 16; ++r)
                        a[r] = next[r];
                }
                if (simd_max(largest) <= 1.e-6f * simd_max(diagonal))
                    break;
            }
            float eigen = lane < 16 ? a[col] : -INFINITY;
            for (uint k = 0; k < 2; ++k) {
                float best = simd_max(eigen);
                uint pick = simd_max(lane < 16 && eigen == best ? lane : 0u);
                if (lane == pick + 16u)
                    for (uint r = 0; r < 16; ++r)
                        basis[(block * 16 + r) * 2 + k] = a[r];
                if (lane == pick)
                    eigen = -INFINITY;
            }
        """,
    )


@lru_cache(maxsize=1)
def _solve_kernel():
    return mx.fast.metal_kernel(
        name="sealkv_contrast_scale_solve",
        input_names=["system", "rhs", "scale"],
        output_names=["result"],
        source=r"""
            // Each of the first 16 lanes owns one augmented matrix row.
            // Positive diagonal damping makes the normal system definite.
            uint block = threadgroup_position_in_grid.x;
            uint lane = thread_position_in_threadgroup.x, row = lane & 15u;
            float a[16], b = rhs[block * 16 + row];
            #pragma unroll
            for (uint j = 0; j < 16; ++j)
                a[j] = system[block * 256 + row * 16 + j];
            #pragma unroll
            for (uint p = 0; p < 16; ++p) {
                float inv = 1.0f / simd_shuffle(a[p], ushort(p));
                float factor = row == p ? 0.0f : a[p] * inv;
            #pragma unroll
                for (uint j = p + 1; j < 16; ++j) {
                    float pivot = simd_shuffle(a[j], ushort(p));
                    a[j] -= factor * pivot;
                }
                b -= factor * simd_shuffle(b, ushort(p));
            }
            if (lane < 16)
                result[block * 16 + row] =
                    bfloat16_t(max(0.f, float(scale[block * 16 + row]) + b / a[row]));
        """,
    )


def top_two(gram):
    blocks = gram.size // 256
    return _basis_kernel()(
        inputs=[gram],
        grid=(blocks * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(*gram.shape[:-1], 2)],
        output_dtypes=[mx.float32],
    )[0]


def adjusted_scale(system, rhs, scale):
    blocks = rhs.size // 16
    return _solve_kernel()(
        inputs=[system, rhs, scale],
        grid=(blocks * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[scale.shape],
        output_dtypes=[mx.bfloat16],
    )[0]
