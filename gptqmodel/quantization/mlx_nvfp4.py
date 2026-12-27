# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for the NVFP4 E2M1/E4M3 block format."""

from __future__ import annotations

from functools import lru_cache


GEMV_MAX_TOKENS = 8
_GEMV_ROWS = 16
_GEMV_LANES = 4
_DECODE_THREADS = 256


_DECODE_HELPERS = r"""
inline float nvfp4_e2m1(uint code) {
    uint index = code & 7u;
    float value;
    if (index == 0u) value = 0.0f;
    else if (index == 1u) value = 0.5f;
    else if (index == 2u) value = 1.0f;
    else if (index == 3u) value = 1.5f;
    else if (index == 4u) value = 2.0f;
    else if (index == 5u) value = 3.0f;
    else if (index == 6u) value = 4.0f;
    else value = 6.0f;
    return (code & 8u) ? -value : value;
}

inline float nvfp4_e4m3(uint code) {
    if (code == 0u) code = 1u;
    if (code >= 127u) return NAN;
    uint exponent = (code >> 3) & 15u;
    uint mantissa = code & 7u;
    if (exponent == 0u) {
        return (float(mantissa) / 8.0f) * 0.015625f;
    }
    return (1.0f + float(mantissa) / 8.0f)
        * metal::exp2(float(exponent) - 7.0f);
}

template <uint BLOCK, typename Packed>
inline void nvfp4_decode_block(
    Packed packed,
    ulong block_base,
    float block_scale,
    thread float* point
) {
    for (uint position = 0u; position < BLOCK; ++position) {
        uint raw = uint(packed[block_base + position / 2u]);
        uint code = (position & 1u) ? (raw >> 4) : (raw & 15u);
        point[position] = nvfp4_e2m1(code) * block_scale;
    }
}
"""


@lru_cache(maxsize=1)
def _gemv_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_nvfp4_gemv",
        input_names=["packed", "scales", "global_scale", "bias", "x"],
        output_names=["output"],
        header=_DECODE_HELPERS,
        source=r"""
            uint tid = thread_position_in_grid.x;
            uint lane = tid & 3u;
            uint row = tid >> 2u;
            if (row >= N) return;
            float global = global_scale[0];
            float acc[M] = {};
            float point[BLOCK];
            for (uint block = lane; block < NB; block += 4u) {
                ulong block_base = (ulong(row) * NB + block) * (BLOCK / 2u);
                float block_scale = nvfp4_e4m3(
                    uint(scales[row * NB + block])) * global;
                nvfp4_decode_block<BLOCK>(
                    packed, block_base, block_scale, point);
                for (uint m = 0u; m < M; ++m) {
                    float sum = 0.0f;
                    for (uint i = 0u; i < BLOCK; ++i) {
                        sum = metal::fma(
                            point[i], x[m * K + block * BLOCK + i], sum);
                    }
                    acc[m] += sum;
                }
            }
            for (uint stride = 1u; stride < 4u; stride <<= 1u) {
                for (uint m = 0u; m < M; ++m) {
                    acc[m] += simd_shuffle_xor(acc[m], ushort(stride));
                }
            }
            if (lane == 0u) {
                for (uint m = 0u; m < M; ++m) {
                    float value = acc[m];
                    if (HAS_BIAS) value += bias[row];
                    output[m * N + row] = value;
                }
            }
        """,
    )


@lru_cache(maxsize=1)
def _decode_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_nvfp4_decode",
        input_names=["packed", "scales", "global_scale"],
        output_names=["weights"],
        header=_DECODE_HELPERS,
        source=r"""
            uint index = thread_position_in_grid.x;
            if (index >= TOTAL) return;
            uint row = index / NB;
            uint block = index % NB;
            float point[BLOCK];
            float block_scale = nvfp4_e4m3(
                uint(scales[index])) * global_scale[0];
            nvfp4_decode_block<BLOCK>(
                packed, ulong(index) * (BLOCK / 2u), block_scale, point);
            for (uint i = 0u; i < BLOCK; ++i) {
                weights[ulong(row) * K + ulong(block) * BLOCK + i] = point[i];
            }
        """,
    )


def nvfp4_gemv_mlx(x, packed, scales, global_scale, *, in_features, bias=None):
    """Fuse NVFP4 block decode with a short-token dot product."""

    import mlx.core as mx

    rows = x.shape[0]
    out_features = packed.shape[0]
    blocks = in_features // 16
    return _gemv_kernel()(
        inputs=[
            packed, scales, global_scale,
            bias if bias is not None else global_scale,
            x,
        ],
        template=[
            ("M", int(rows)), ("K", int(in_features)),
            ("N", int(out_features)), ("NB", int(blocks)),
            ("BLOCK", 16), ("HAS_BIAS", bias is not None),
        ],
        grid=(
            ((out_features + _GEMV_ROWS - 1) // _GEMV_ROWS)
            * _GEMV_ROWS * _GEMV_LANES,
            1, 1,
        ),
        threadgroup=(_GEMV_ROWS * _GEMV_LANES, 1, 1),
        output_shapes=[(rows, out_features)],
        output_dtypes=[mx.float32],
    )[0]


def nvfp4_decode_mlx(packed, scales, global_scale, *, in_features):
    """Decode a contiguous tile of NVFP4 rows into dense FP32 weights."""

    import mlx.core as mx

    out_features = packed.shape[0]
    blocks = in_features // 16
    return _decode_kernel()(
        inputs=[packed, scales, global_scale],
        template=[
            ("K", int(in_features)), ("NB", int(blocks)),
            ("BLOCK", 16), ("TOTAL", int(out_features * blocks)),
        ],
        grid=(out_features * blocks, 1, 1),
        threadgroup=(_DECODE_THREADS, 1, 1),
        output_shapes=[(out_features, in_features)],
        output_dtypes=[mx.float32],
    )[0]


__all__ = [
    "GEMV_MAX_TOKENS",
    "nvfp4_decode_mlx",
    "nvfp4_gemv_mlx",
]
