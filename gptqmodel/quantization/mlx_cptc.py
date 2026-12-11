# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for the CPTC tail-biting trellis format."""

from __future__ import annotations

from functools import lru_cache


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


_GEMV_ROWS = 16
_GEMV_LANES = 4
_DECODE_THREADS = 256


def _scale_kernel_input(scales):
    """Bind a CPTC scale anchor to the Metal kernel input.

    In-stream log8 payloads store a scalar anchor.  MLX lowers a rank-zero
    argument to a Metal scalar, but the kernels index the anchor as
    ``scales[0]``, so bind it as a one-element vector instead.
    """
    if scales is None:
        return None, False
    instream = scales.ndim == 0
    return (scales.reshape(1) if instream else scales), instream


def _prefill_matmul_mode(scales):
    """Select the compensated prefill matmul for compact codebooks.

    Compact codebooks (absolute BF16 tables and scalar in-stream anchors)
    need FP32-accurate operands.  A BF16 table already holds exact values,
    so only the activation needs a residual split.
    """
    compact = scales is None or scales.ndim == 0
    return compact, scales is None


_DECODE_HELPERS = r"""
inline float cptc_e2m5(uint code) {
    uint exponent = (code >> 5) & 3u;
    uint mantissa = code & 31u;
    uint units = exponent == 0u
        ? mantissa
        : (mantissa + 32u) << (exponent - 1u);
    float value = float(units) * 0.03125f;
    if ((code & 127u) == 127u) value = NAN;
    return code >= 128u ? -value : value;
}

template <bool ABSOLUTE_TABLE, typename Table>
inline float cptc_lookup(Table table, uint index) {
    if (ABSOLUTE_TABLE) return as_type<float>(uint(ushort(table[index])) << 16u);
    return cptc_e2m5(uint(table[index]));
}

template <uint BITS, typename Packed>
inline float cptc_instream_scale(Packed packed, ulong offset, float anchor) {
    uint code = 0u;
    for (uint bit = 0u; bit < 8u; ++bit) {
        uint parity = 0u;
        for (uint byte = 0u; byte < BITS; ++byte) {
            parity ^= uint(packed[offset + bit * BITS + byte]);
        }
        code |= (popcount(parity) & 1u) << bit;
    }
    return code == 0u ? 0.0f : anchor * exp2((float(code) - 128.0f) / 32.0f);
}

template <uint BLOCK, uint BITS, uint BLOCK_BYTES, uint STATE_MASK,
          uint SHIFT, uint TABLE_SIZE, bool ABSOLUTE_TABLE, bool INSTREAM_SCALES,
          typename Packed, typename Table, typename Coeffs>
inline void cptc_decode_block(
    Packed packed,
    Table table,
    Coeffs coeffs,
    ulong block_base,
    float scale,
    thread float* point
) {
    const uint coeff0 = uint(coeffs[0]);
    const uint coeff1 = uint(coeffs[1]);
    float value_scale = scale;
    for (uint position = 0u; position < BLOCK; ++position) {
        if (INSTREAM_SCALES && position % 64u == 0u) {
            value_scale = cptc_instream_scale<BITS>(packed, block_base + position * BITS / 8u, scale);
        }
        const uint bit = position * BITS;
        const uint byte = bit >> 3;
        const uint shift = bit & 7u;
        const uint next = (byte + 1u) % BLOCK_BYTES;
        const uint after = (byte + 2u) % BLOCK_BYTES;
        uint window = uint(packed[block_base + byte]);
        window |= uint(packed[block_base + next]) << 8;
        window |= uint(packed[block_base + after]) << 16;
        const uint state = (window >> shift) & STATE_MASK;
        uint index = ((state * coeff0) & 0xFFFFu) >> SHIFT;
        index += ((state * coeff1) & 0xFFFFu) >> SHIFT;
        float value;
        if (index >= TABLE_SIZE) {
            const uint mirrored = 2u * (TABLE_SIZE - 1u) - index;
            value = -cptc_lookup<ABSOLUTE_TABLE>(table, mirrored);
        } else {
            value = cptc_lookup<ABSOLUTE_TABLE>(table, index);
        }
        point[position] = value * value_scale;
    }
}

// GEMV variant: the decoded value goes straight into the dot product, so a
// 128- or 256-value block never has to live in registers. Materializing
// ``float point[BLOCK]`` spills a thread's whole budget to local memory.
template <uint BLOCK, uint BITS, uint BLOCK_BYTES, uint STATE_MASK,
          uint SHIFT, uint TABLE_SIZE, bool ABSOLUTE_TABLE, bool INSTREAM_SCALES,
          typename Packed, typename Table, typename Coeffs, typename X>
inline void cptc_decode_dot(
    Packed packed,
    Table table,
    Coeffs coeffs,
    ulong block_base,
    float scale,
    uint k_base,
    uint K,
    X x,
    uint M,
    thread float* acc
) {
    const uint coeff0 = uint(coeffs[0]);
    const uint coeff1 = uint(coeffs[1]);
    float value_scale = scale;
    for (uint position = 0u; position < BLOCK; ++position) {
        if (INSTREAM_SCALES && position % 64u == 0u) {
            value_scale = cptc_instream_scale<BITS>(packed, block_base + position * BITS / 8u, scale);
        }
        const uint bit = position * BITS;
        const uint byte = bit >> 3;
        const uint shift = bit & 7u;
        const uint next = (byte + 1u) % BLOCK_BYTES;
        const uint after = (byte + 2u) % BLOCK_BYTES;
        uint window = uint(packed[block_base + byte]);
        window |= uint(packed[block_base + next]) << 8;
        window |= uint(packed[block_base + after]) << 16;
        const uint state = (window >> shift) & STATE_MASK;
        uint index = ((state * coeff0) & 0xFFFFu) >> SHIFT;
        index += ((state * coeff1) & 0xFFFFu) >> SHIFT;
        float value;
        if (index >= TABLE_SIZE) {
            const uint mirrored = 2u * (TABLE_SIZE - 1u) - index;
            value = -cptc_lookup<ABSOLUTE_TABLE>(table, mirrored);
        } else {
            value = cptc_lookup<ABSOLUTE_TABLE>(table, index);
        }
        const uint col = k_base + position;
        if (col < K) {
            value *= value_scale;
            for (uint m = 0u; m < M; ++m) {
                acc[m] = metal::fma(value, x[ulong(m) * K + col], acc[m]);
            }
        }
    }
}
"""


@lru_cache(maxsize=1)
def _gemv_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_cptc_gemv",
        input_names=["packed", "table", "coeffs", "scales", "bias", "x"],
        output_names=["output"],
        header=_DECODE_HELPERS,
        source=r"""
            uint tid = thread_position_in_grid.x;
            uint lane = tid & 3u;
            uint row = tid >> 2u;
            if (row >= N) return;
            float acc[M] = {};
            for (uint block = lane; block < NB; block += 4u) {
                ulong block_base = (ulong(row) * NB + block) * BLOCK_BYTES;
                float scale = ABSOLUTE_TABLE ? 1.0f : float(scales[INSTREAM_SCALES ? 0u : row * NB + block]);
                cptc_decode_dot<BLOCK, BITS, BLOCK_BYTES, STATE_MASK,
                                SHIFT, TABLE_SIZE, ABSOLUTE_TABLE, INSTREAM_SCALES>(
                    packed, table, coeffs, block_base, scale,
                    block * BLOCK, K, x, M, acc);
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
        name="gptqmodel_cptc_decode",
        input_names=["packed", "table", "coeffs", "scales"],
        output_names=["weights"],
        header=_DECODE_HELPERS,
        source=r"""
            uint index = thread_position_in_grid.x;
            if (index >= TOTAL) return;
            uint row = index / NB;
            uint block = index % NB;
            float point[BLOCK];
            ulong block_base = ulong(index) * BLOCK_BYTES;
            float scale = ABSOLUTE_TABLE ? 1.0f : float(scales[INSTREAM_SCALES ? 0u : row * NB + block]);
            cptc_decode_block<BLOCK, BITS, BLOCK_BYTES, STATE_MASK,
                              SHIFT, TABLE_SIZE, ABSOLUTE_TABLE, INSTREAM_SCALES>(
                packed, table, coeffs, block_base, scale, point);
            for (uint i = 0u; i < BLOCK; ++i) {
                ulong col = ulong(block) * BLOCK + i;
                if (col < K) weights[ulong(row) * K + col] = point[i];
            }
        """,
    )


def cptc_gemv_mlx(x, packed, table, coeffs, scales, *, bits, trellis_depth,
                  table_q, block_size, in_features, bias=None):
    """Fuse CPTC block decode with a short-token dot product."""

    import mlx.core as mx

    rows = x.shape[0]
    out_features, nblocks = packed.shape[:2]
    block_bytes = packed.shape[2]
    shift = 16 - min(table_q, trellis_depth)
    scale_input, instream_scales = _scale_kernel_input(scales)
    return _gemv_kernel()(
        inputs=[
            packed, table, coeffs, scale_input if scale_input is not None else table,
            bias if bias is not None else table,
            x,
        ],
        template=[
            ("M", int(rows)), ("K", int(in_features)),
            ("N", int(out_features)), ("NB", int(nblocks)),
            ("BLOCK", int(block_size)), ("BLOCK_BYTES", int(block_bytes)),
            ("BITS", int(bits)), ("SHIFT", int(shift)),
            ("STATE_MASK", (1 << int(trellis_depth)) - 1),
            ("TABLE_SIZE", 1 << int(table_q)),
            ("ABSOLUTE_TABLE", scales is None),
            ("INSTREAM_SCALES", instream_scales),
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


def cptc_decode_mlx(packed, table, coeffs, scales, *, bits, trellis_depth,
                    table_q, block_size, in_features):
    """Decode a contiguous tile of CPTC rows into dense FP32 weights."""

    import mlx.core as mx

    out_features, nblocks, block_bytes = packed.shape
    shift = 16 - min(table_q, trellis_depth)
    scale_input, instream_scales = _scale_kernel_input(scales)
    return _decode_kernel()(
        inputs=[packed, table, coeffs, scale_input if scale_input is not None else table],
        template=[
            ("K", int(in_features)), ("NB", int(nblocks)),
            ("BLOCK", int(block_size)), ("BLOCK_BYTES", int(block_bytes)),
            ("BITS", int(bits)), ("SHIFT", int(shift)),
            ("STATE_MASK", (1 << int(trellis_depth)) - 1),
            ("TABLE_SIZE", 1 << int(table_q)),
            ("ABSOLUTE_TABLE", scales is None),
            ("INSTREAM_SCALES", instream_scales),
            ("TOTAL", int(out_features * nblocks)),
        ],
        grid=(out_features * nblocks, 1, 1),
        threadgroup=(_DECODE_THREADS, 1, 1),
        output_shapes=[(out_features, in_features)],
        output_dtypes=[mx.float32],
    )[0]


def hadamard_mlx(x, *, transpose: bool = False):
    """Apply the normalized Hadamard transform used by CPTC YAQA."""

    import mlx.core as mx

    from ..quantization.rotation.hadamard_utils import get_hadK

    width = x.shape[-1]
    hadk, k = get_hadK(width, transpose)
    values = x.astype(mx.float32).reshape(-1, width, 1)
    while values.shape[1] > k:
        values = values.reshape(
            values.shape[0], values.shape[1] // 2, 2, values.shape[2],
        )
        left = values[:, :, 0, :]
        right = values[:, :, 1, :]
        values = mx.stack((left + right, left - right), axis=2).reshape(
            values.shape[0], values.shape[1], -1,
        )
    if k > 1:
        values = mx.matmul(mx.array(hadk.numpy()), values)
    return values.reshape(x.shape) / (width ** 0.5)


def cptc_decode_yaqa_mlx(
    packed,
    table,
    coeffs,
    scales,
    *,
    bits,
    trellis_depth,
    table_q,
    block_size,
    in_features,
    out_features,
    tile_rows,
    tile_columns,
):
    """Decode the tile-packed CPTC YAQA weight into its rotated basis."""


    rows = out_features // tile_rows
    columns = in_features // tile_columns
    decoded = cptc_decode_mlx(
        packed,
        table,
        coeffs,
        scales,
        bits=bits,
        trellis_depth=trellis_depth,
        table_q=table_q,
        block_size=block_size,
        in_features=columns * block_size,
    )
    return decoded.reshape(
        rows, columns, tile_rows, tile_columns,
    ).transpose(0, 2, 1, 3).reshape(out_features, in_features)


__all__ = [
    "GEMV_MAX_TOKENS",
    "GEMV_MAX_TOKENS_WIDE",
    "GEMV_MIN_OUT_RATIO",
    "gemv_applies",
    "_prefill_matmul_mode",
    "_scale_kernel_input",
    "cptc_decode_mlx",
    "cptc_decode_yaqa_mlx",
    "cptc_gemv_mlx",
    "hadamard_mlx",
]
