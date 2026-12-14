# SPDX-License-Identifier: Apache-2.0
"""Seal-time key and value scale fits for the MLX SealKV cache."""

from functools import lru_cache

import mlx.core as mx

from .sealkv_mlx import _REPLAY_HELPERS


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


def unpack_rate2(packed, book):
    """Expand the four overlapping CPTC windows that start in each byte."""
    low = packed.astype(mx.uint32)
    words = low | (mx.roll(low, -1, axis=-1) << 8)
    shifts = 2 * mx.arange(4, dtype=mx.uint32)
    indices = ((words[..., None] >> shifts) & 1023).reshape(*packed.shape[:-1], packed.shape[-1] * 4)
    return book[indices]


@lru_cache(maxsize=1)
def _value_scale_kernel():
    return mx.fast.metal_kernel(
        name="sealkv_fit_value_scales",
        input_names=["residual", "packed", "book"],
        output_names=["scales"],
        header=_REPLAY_HELPERS,
        source=r"""
            // One SIMD group reads four contiguous rows. The block size is
            // divisible by four, so a group never crosses a block or head.
            const uint group = thread_position_in_grid.x / 32u;
            const uint lane = thread_index_in_simdgroup;
            float4 rhs = 0.0f;
            float4 energy = 0.0f;
            float3 first = 0.0f;
            float3 rest = 0.0f;
            #pragma unroll
            for (uint col = lane; col < WIDTH; col += 32u) {
                float4 code, target;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const ulong row = ulong(group) * 4u + i;
                    code[i] = book[sealkv_window<2u, WIDTH / 4u>(packed + row * (WIDTH / 4u), col)];
                    target[i] = residual[row * WIDTH + col];
                }
                energy += code * code;
                if (GROUPED) {
                    const float sum = target.x + target.y + target.z + target.w;
                    rhs += code * (target + sum);
                    first += code.x * code.yzw;
                    rest += float3(code.y * code.z, code.y * code.w, code.z * code.w);
                } else {
                    rhs += code * target;
                }
            }
            energy = simd_sum(energy);
            rhs = simd_sum(rhs);
            if (GROUPED) {
                // The normal matrix is C C^T plus the individual row energies.
                // Each of the first four lanes owns one row of that system.
                first = simd_sum(first);
                rest = simd_sum(rest);
                const uint row = lane & 3u;
                const float4 rows[4] = {
                    float4(2 * energy.x, first.x, first.y, first.z),
                    float4(first.x, 2 * energy.y, rest.x, rest.y),
                    float4(first.y, rest.x, 2 * energy.z, rest.z),
                    float4(first.z, rest.y, rest.z, 2 * energy.w)
                };
                float4 a = rows[row];
                a[row] = max(a[row], 1.e-10f);
                float b = rhs[row];
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) {
                    const float inv = 1.0f / simd_shuffle(a[p], p);
                    const float factor = row == p ? 0.0f : a[p] * inv;
                    #pragma unroll
                    for (uint j = p + 1u; j < 4u; ++j)
                        a[j] -= factor * simd_shuffle(a[j], p);
                    b -= factor * simd_shuffle(b, p);
                }
                if (lane < 4u)
                    scales[group * 4u + lane] = bfloat16_t(max(0.0f, b / a[row]));
            } else if (lane < 4u) {
                scales[group * 4u + lane] = bfloat16_t(max(0.0f, rhs[lane] / max(energy[lane], 1.e-10f)));
            }
        """,
    )


def fit_value_scales(residual, packed, book, *, grouped):
    """Fit the existing BF16 value scales after rate-2 trellis encoding."""
    width = residual.shape[-1]
    scale_shape = (*residual.shape[:-1], 1)
    if not residual.size:
        return mx.empty(scale_shape, dtype=mx.bfloat16)
    if mx.default_device() == mx.gpu:
        return _value_scale_kernel()(
            inputs=[residual, packed, book],
            output_shapes=[scale_shape],
            output_dtypes=[mx.bfloat16],
            template=[("WIDTH", width), ("GROUPED", grouped)],
            grid=(residual.size // width * 8, 1, 1),
            threadgroup=(128, 1, 1),
        )[0]

    codes = unpack_rate2(packed, book)
    if grouped:
        codes = codes.reshape(-1, 4, width)
        target = residual.reshape(codes.shape)
        gram = codes @ codes.swapaxes(-1, -2)
        energy = mx.maximum(mx.diagonal(gram, axis1=-2, axis2=-1)[..., None], 1.e-10 / 2)
        rhs = mx.sum(codes * (target + target.sum(axis=-2, keepdims=True)), axis=-1, keepdims=True)
        scales = mx.linalg.solve(gram + mx.eye(4) * energy, rhs, stream=mx.cpu)
    else:
        energy = mx.maximum(mx.sum(mx.square(codes), axis=-1, keepdims=True), 1.e-10)
        scales = mx.sum(residual * codes, axis=-1, keepdims=True) / energy
    return mx.maximum(scales, 0).astype(mx.bfloat16).reshape(scale_shape)
