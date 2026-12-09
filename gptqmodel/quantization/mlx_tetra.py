# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for the packed Tetra 24-coordinate codec."""

from __future__ import annotations

from functools import lru_cache

import numpy as np


# The fused GEMV accumulates in FP32, so it is the exact path and stays in use
# for the single-token decode step on every layer shape. Above eight rows the
# one-shot decode plus matmul is faster on a square layer, but it runs on the
# reduced-precision matrix units; a layer at least twice as wide as it is deep
# fills the GPU with the GEMV's four lanes per column and keeps the exact path
# to sixteen rows.
GEMV_MAX_TOKENS = 8
GEMV_MAX_TOKENS_WIDE = 16
GEMV_MIN_OUT_RATIO = 2


def gemv_applies(rows, in_features, out_features):
    if rows <= GEMV_MAX_TOKENS:
        return True
    return (
        rows <= GEMV_MAX_TOKENS_WIDE
        and out_features >= GEMV_MIN_OUT_RATIO * in_features
    )


_GEMV_ROWS = 32
_GEMV_LANES = 4
_DECODE_THREADS = 256


@lru_cache(maxsize=1)
def _host_tables():
    from .tetra_codec import tetra_tables

    tables = tetra_tables("cpu")
    return {
        "prefixes": tables.prefixes.numpy().astype(np.uint8, copy=False),
        "branches": tables.branches.numpy().astype(np.uint16, copy=False),
        "suffixes": tables.suffixes.numpy().astype(np.uint8, copy=False),
        "rows": tables.rows.numpy().astype(np.uint32, copy=False),
        "values": tables.values.numpy().astype(np.int8, copy=False),
        "order": tables.order.numpy().astype(np.uint8, copy=False),
    }


@lru_cache(maxsize=1)
def tetra_metal_tables():
    """Return the Tetra trellis/rank tables as MLX arrays, uploaded once."""

    import mlx.core as mx

    host = _host_tables()
    tables = (
        mx.array(host["prefixes"]),
        mx.array(host["branches"]),
        mx.array(host["suffixes"]),
        mx.array(host["rows"]),
        mx.array(host["values"]),
        mx.array(host["order"]),
    )
    mx.eval(*tables)
    return tables


_DECODE_HELPERS = r"""
template <typename Codes>
inline ulong tetra_word(Codes codes, ulong block) {
    auto source = codes + block * 6ul;
    return ulong(source[0])
        | (ulong(source[1]) << 8)
        | (ulong(source[2]) << 16)
        | (ulong(source[3]) << 24)
        | (ulong(source[4]) << 32)
        | (ulong(source[5]) << 40);
}

template <typename Prefixes, typename Branches, typename Suffixes,
          typename Rows, typename Values, typename Order>
inline float tetra_decode_block(
    ulong word,
    Prefixes prefixes,
    Branches branches,
    Suffixes suffixes,
    Rows rows,
    Values values,
    Order order,
    thread float* point
) {
    const uint p = uint(word & 1ul);
    const uint r = uint((word >> 1) & 1ul);
    const uint s8 = uint((word >> 2) & 63ul);
    const uint b1 = uint((word >> 8) & 1ul);
    const uint i1 = uint((word >> 9) & 2047ul);
    const uint b2 = uint((word >> 20) & 15ul);
    const uint i2 = uint((word >> 24) & 2047ul);
    const uint b3 = uint((word >> 35) & 1ul);
    const uint i3 = uint((word >> 36) & 2047ul);
    const uint gain = uint(word >> 47);

    const uint c1 = uint(prefixes[s8 * 2u + b1]);
    const uint branch = uint(branches[s8 * 16u + b2]);
    const uint c2 = branch & 255u;
    const uint s16 = (branch >> 8) & 63u;
    const uint c3 = uint(suffixes[s16 * 2u + b3]);
    const uint mid = i2 < 1240u ? 1u : 0u;
    const uint row1 = uint(rows[r * 2048u + i1]);
    const uint row2 = uint(rows[mid ? i2 : 808u + i2]);
    const uint r3 = p ^ r ^ (mid ? 0u : 1u);
    const uint row3 = uint(rows[r3 * 2048u + i3]);
    const uint patterns[3] = {c1, c2, c3};
    const uint ranks[3] = {row1, row2, row3};

    for (uint section = 0u; section < 3u; ++section) {
        for (uint coordinate = 0u; coordinate < 8u; ++coordinate) {
            const uint bit = (patterns[section] >> coordinate) & 1u;
            const uint rank = (ranks[section] >> (4u * coordinate)) & 15u;
            const uint value_index = (p + 2u * bit) * 8u + rank;
            const uint position = uint(order[section * 8u + coordinate]);
            point[position] = float(values[value_index]);
        }
    }
    return gain;
}

inline float tetra_scale(thread const float* point, float row_scale, float gain) {
    float norm_sq = 0.0f;
    for (uint i = 0u; i < 24u; ++i) norm_sq = metal::fma(point[i], point[i], norm_sq);
    if (norm_sq == 0.0f) return 0.0f;
    return row_scale * gain * metal::rsqrt(norm_sq);
}
"""


@lru_cache(maxsize=1)
def _gemv_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_tetra_gemv",
        input_names=[
            "codes", "row_scales", "gains", "bias", "x",
            "prefixes", "branches", "suffixes", "rows", "values", "order",
        ],
        output_names=["output"],
        header=_DECODE_HELPERS,
        source=r"""
            uint tid = thread_position_in_grid.x;
            uint lane = tid & 3u;
            uint row = tid >> 2u;
            if (row >= N) return;
            float acc[M] = {};
            float point[24];
            for (uint block = lane; block < NB; block += 4u) {
                ulong word = tetra_word(codes, ulong(row) * NB + block);
                uint gain_index = uint(tetra_decode_block(
                    word, prefixes, branches, suffixes, rows, values, order, point
                ));
                float scale = tetra_scale(point, row_scales[row], gains[gain_index]);
                for (uint m = 0u; m < M; ++m) {
                    float sum = 0.0f;
                    for (uint i = 0u; i < 24u; ++i) {
                        sum = metal::fma(
                            point[i], x[m * K + block * 24u + i], sum);
                    }
                    acc[m] = metal::fma(sum, scale, acc[m]);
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
        name="gptqmodel_tetra_decode",
        input_names=[
            "codes", "row_scales", "gains",
            "prefixes", "branches", "suffixes", "rows", "values", "order",
        ],
        output_names=["weights"],
        header=_DECODE_HELPERS,
        source=r"""
            uint index = thread_position_in_grid.x;
            if (index >= TOTAL) return;
            uint row = index / NB;
            uint block = index % NB;
            float point[24];
            ulong word = tetra_word(codes, ulong(index));
            uint gain_index = uint(tetra_decode_block(
                word, prefixes, branches, suffixes, rows, values, order, point
            ));
            float scale = tetra_scale(point, row_scales[row], gains[gain_index]);
            for (uint i = 0u; i < 24u; ++i) {
                weights[ulong(row) * K + ulong(block) * 24u + i] = point[i] * scale;
            }
        """,
    )


def tetra_gemv_mlx(x, codes, row_scales, gains, bias=None):
    """Fuse Tetra block decode with a short-token dot product."""

    import mlx.core as mx

    rows = x.shape[0]
    out_features, nblocks = codes.shape[:2]
    tables = tetra_metal_tables()
    return _gemv_kernel()(
        inputs=[
            codes, row_scales, gains,
            bias if bias is not None else row_scales,
            x, *tables,
        ],
        template=[
            ("M", int(rows)), ("K", int(nblocks * 24)),
            ("NB", int(nblocks)), ("N", int(out_features)),
            ("HAS_BIAS", bias is not None),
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


def tetra_decode_mlx(codes, row_scales, gains):
    """Decode a contiguous tile of Tetra rows into dense FP32 weights."""

    import mlx.core as mx

    out_features, nblocks = codes.shape[:2]
    tables = tetra_metal_tables()
    return _decode_kernel()(
        inputs=[codes, row_scales, gains, *tables],
        template=[
            ("NB", int(nblocks)), ("K", int(nblocks * 24)),
            ("TOTAL", int(out_features * nblocks)),
        ],
        grid=(out_features * nblocks, 1, 1),
        threadgroup=(_DECODE_THREADS, 1, 1),
        output_shapes=[(out_features, nblocks * 24)],
        output_dtypes=[mx.float32],
    )[0]


__all__ = [
    "GEMV_MAX_TOKENS",
    "GEMV_MAX_TOKENS_WIDE",
    "GEMV_MIN_OUT_RATIO",
    "gemv_applies",
    "tetra_decode_mlx",
    "tetra_gemv_mlx",
    "tetra_metal_tables",
]
