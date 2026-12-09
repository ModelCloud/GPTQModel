# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for the native LLVQ shell-index format.

LLVQ stores a 47-bit shape index and one gain bit in six little-endian bytes.
The shape index is an unranking position in the Leech-lattice ball, so the
decoder walks the same suffix-count tables as the portable Torch codec.  The
tables live on the GPU once per process; the kernels below decode a block or
fuse the decode into a short-token dot product.
"""

from __future__ import annotations

import math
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
    from .llvq_codec import _cpu_tables

    tables = _cpu_tables()
    return {
        "offsets": tables.offsets.numpy().astype(np.int64, copy=False),
        "groups": tables.group.numpy().astype(np.uint8, copy=False),
        "order": tables.order.numpy().astype(np.uint8, copy=False),
        "golay": tables.golay.numpy().astype(np.uint8, copy=False),
        "values": tables.values.numpy().astype(np.int8, copy=False),
        "cumulative": tables.cumulative.numpy().astype(np.int64, copy=False),
    }


@lru_cache(maxsize=1)
def llvq_metal_tables():
    """Return the LLVQ shell tables as MLX arrays, uploaded once."""

    import mlx.core as mx

    host = _host_tables()
    tables = (
        mx.array(host["offsets"]),
        mx.array(host["groups"]),
        mx.array(host["order"]),
        mx.array(host["golay"]),
        mx.array(host["values"]),
        mx.array(host["cumulative"]),
    )
    mx.eval(*tables)
    return tables


_DECODE_HELPERS = r"""
template <typename Codes>
inline ulong llvq_word(Codes codes, ulong block) {
    auto source = codes + block * 6ul;
    return ulong(source[0])
        | (ulong(source[1]) << 8)
        | (ulong(source[2]) << 16)
        | (ulong(source[3]) << 24)
        | (ulong(source[4]) << 32)
        | (ulong(source[5]) << 40);
}

template <typename Offsets>
inline uint llvq_coset(
    ulong shape,
    Offsets offsets
) {
    uint lo = 0u;
    uint hi = 8192u;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        if (ulong(offsets[mid]) <= shape) lo = mid;
        else hi = mid;
    }
    return lo;
}

template <typename Codes, typename Offsets, typename Groups, typename Order,
          typename Golay, typename Values, typename Cumulative>
inline float llvq_decode_block(
    Codes codes,
    ulong block,
    Offsets offsets,
    Groups groups,
    Order order,
    Golay golay,
    Values values,
    Cumulative cumulative,
    thread float* point
) {
    const ulong word = llvq_word(codes, block);
    const uint gain = uint(word >> 47);
    const ulong shape = word & ((1ul << 47) - 1ul);
    const uint coset = llvq_coset(shape, offsets);
    const uint message = coset & 4095u;
    const uint initial_parity = coset >> 12;
    uint parity = initial_parity;
    long rank = long(shape - ulong(offsets[coset]));
    long remaining = 192;
    const uint group = uint(groups[coset]);

    for (uint i = 0u; i < 24u; ++i) {
        const ulong base = ((ulong(group) * 24ul + ulong(i)) * 193ul
            + ulong(remaining)) * 2ul + ulong(parity);
        auto counts = cumulative + base * 7ul;
        uint symbol = 0u;
        while (symbol < 6u && counts[symbol] <= rank) symbol += 1u;
        const int value = int(values[(group * 24u + i) * 7u + symbol]);
        if (symbol > 0u) rank -= counts[symbol - 1u];
        const uint residue = initial_parity
            + 2u * uint(golay[message * 24u + order[message * 24u + i]]);
        parity ^= uint((value - int(residue)) >> 2) & 1u;
        remaining -= long(value * value);
        point[order[message * 24u + i]] = float(value);
    }
    return gain;
}

inline float llvq_scale(
    thread const float* point,
    float row_scale,
    float gain
) {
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
        name="gptqmodel_llvq_gemv",
        input_names=[
            "codes", "row_scales", "gains", "bias", "x",
            "offsets", "groups", "order", "golay", "values", "cumulative",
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
                uint gain_index = uint(llvq_decode_block(
                    codes, ulong(row) * NB + block, offsets, groups, order,
                    golay, values, cumulative, point
                ));
                float gain = gains[gain_index];
                float scale = llvq_scale(point, row_scales[row], gain);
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
        name="gptqmodel_llvq_decode",
        input_names=[
            "codes", "row_scales", "gains",
            "offsets", "groups", "order", "golay", "values", "cumulative",
        ],
        output_names=["weights"],
        header=_DECODE_HELPERS,
        source=r"""
            uint index = thread_position_in_grid.x;
            if (index >= TOTAL) return;
            uint row = index / NB;
            uint block = index % NB;
            float point[24];
            uint gain_index = uint(llvq_decode_block(
                codes, ulong(index), offsets, groups, order,
                golay, values, cumulative, point
            ));
            float gain = gains[gain_index];
            float scale = llvq_scale(point, row_scales[row], gain);
            for (uint i = 0u; i < 24u; ++i) {
                weights[ulong(row) * K + ulong(block) * 24u + i] = point[i] * scale;
            }
        """,
    )


@lru_cache(maxsize=1)
def _rotate_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_llvq_rotate",
        input_names=["x", "signs"],
        output_names=["output"],
        source=r"""
            // One lane per element.  The first five butterflies stay inside a
            // warp and run as register shuffles; the wider strides ping-pong
            // through two threadgroup buffers with one barrier each instead of
            // the two the serial loop spent per stride.
            threadgroup float buffers[2][M];
            uint row = threadgroup_position_in_grid.x;
            uint block = threadgroup_position_in_grid.y;
            uint lane = thread_position_in_threadgroup.x;
            ulong offset = ulong(block) * M;
            float value = x[ulong(row) * K + offset + lane]
                * signs[offset + lane];

            for (uint width = 1u; width < 32u && width < M; width <<= 1u) {
                float other = simd_shuffle_xor(value, width);
                value = (lane & width) == 0u
                    ? value + other
                    : other - value;
            }
            for (uint width = 32u, stage = 0u; width < M;
                 width <<= 1u, ++stage) {
                uint slot = stage & 1u;
                buffers[slot][lane] = value;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float other = buffers[slot][lane ^ width];
                value = (lane & width) == 0u
                    ? value + other
                    : other - value;
            }
            float scale = metal::rsqrt(float(M));
            output[ulong(row) * K + offset + lane] = value * scale;
        """,
    )


def llvq_rotate_mlx(x, signs, *, width, blocks):
    """Apply LLVQ's signed Walsh-Hadamard input rotation."""

    import mlx.core as mx

    rows = x.size // x.shape[-1]
    if width > 4096:
        # Metal threadgroup memory tops out at 32 KiB and the shuffle kernel
        # ping-pongs two `width`-float buffers. Very wide power-of-two blocks
        # use the lazy MLX graph instead of failing to compile.
        values = x.reshape(rows, x.shape[-1]) * signs
        values = values.reshape(rows, int(blocks), int(width))
        stride = 1
        while stride < width:
            values = values.reshape(
                rows, int(blocks), width // (2 * stride), 2, stride,
            )
            left = values[..., 0, :]
            right = values[..., 1, :]
            values = mx.stack((left + right, left - right), axis=-2).reshape(
                rows, int(blocks), width,
            )
            stride *= 2
        return (values / math.sqrt(width)).reshape(rows, x.shape[-1])
    return _rotate_kernel()(
        inputs=[x.reshape(rows, x.shape[-1]), signs],
        template=[("M", int(width)), ("K", int(x.shape[-1]))],
        grid=(rows * int(width), int(blocks), 1),
        threadgroup=(int(width), 1, 1),
        output_shapes=[(rows, x.shape[-1])],
        output_dtypes=[mx.float32],
    )[0]


def llvq_gemv_mlx(x, codes, row_scales, gains, bias=None):
    """Fuse LLVQ block decode with a short-token dot product."""

    import mlx.core as mx

    rows = x.shape[0]
    out_features = codes.shape[0]
    nblocks = codes.shape[1]
    tables = llvq_metal_tables()
    return _gemv_kernel()(
        inputs=[
            codes, row_scales, gains,
            bias if bias is not None else row_scales,
            x, *tables,
        ],
        template=[
            ("M", int(rows)), ("K", int(nblocks * 24)),
            ("NB", int(nblocks)), ("N", int(out_features)),
            ("ROWS", _GEMV_ROWS), ("HAS_BIAS", bias is not None),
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


def llvq_decode_mlx(codes, row_scales, gains):
    """Decode a contiguous tile of LLVQ rows into dense FP32 weights."""

    import mlx.core as mx

    out_features, nblocks = codes.shape[:2]
    tables = llvq_metal_tables()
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
    "llvq_decode_mlx",
    "llvq_gemv_mlx",
    "llvq_metal_tables",
    "llvq_rotate_mlx",
]
