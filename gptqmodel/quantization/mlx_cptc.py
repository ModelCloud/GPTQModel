# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for the CPTC E2M5 tail-biting trellis format."""

from __future__ import annotations

from functools import lru_cache


# The fused kernel decodes codes in registers, so it stays ahead of a decoded
# weight multiply up to these row counts on an M5 Ultra.
GEMV_MAX_TOKENS = 64
_GEMV_ROWS = 16
_GEMV_LANES = 4
_DECODE_THREADS = 256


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

template <uint BLOCK, uint BITS, uint BLOCK_BYTES, uint STATE_MASK,
          uint SHIFT, uint TABLE_SIZE,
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
    for (uint position = 0u; position < BLOCK; ++position) {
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
            value = -cptc_e2m5(uint(table[mirrored]));
        } else {
            value = cptc_e2m5(uint(table[index]));
        }
        point[position] = value * scale;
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
            float point[BLOCK];
            for (uint block = lane; block < NB; block += 4u) {
                ulong block_base = (ulong(row) * NB + block) * BLOCK_BYTES;
                float scale = scales[row * NB + block];
                cptc_decode_block<BLOCK, BITS, BLOCK_BYTES, STATE_MASK,
                                  SHIFT, TABLE_SIZE>(
                    packed, table, coeffs, block_base, scale, point);
                for (uint m = 0u; m < M; ++m) {
                    float sum = 0.0f;
                    for (uint i = 0u; i < BLOCK; ++i) {
                        uint col = block * BLOCK + i;
                        if (col < K) {
                            sum = metal::fma(point[i], x[m * K + col], sum);
                        }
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
            float scale = scales[row * NB + block];
            cptc_decode_block<BLOCK, BITS, BLOCK_BYTES, STATE_MASK,
                              SHIFT, TABLE_SIZE>(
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
    return _gemv_kernel()(
        inputs=[
            packed, table, coeffs, scales,
            bias if bias is not None else scales,
            x,
        ],
        template=[
            ("M", int(rows)), ("K", int(in_features)),
            ("N", int(out_features)), ("NB", int(nblocks)),
            ("BLOCK", int(block_size)), ("BLOCK_BYTES", int(block_bytes)),
            ("BITS", int(bits)), ("SHIFT", int(shift)),
            ("STATE_MASK", (1 << int(trellis_depth)) - 1),
            ("TABLE_SIZE", 1 << int(table_q)),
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
    return _decode_kernel()(
        inputs=[packed, table, coeffs, scales],
        template=[
            ("K", int(in_features)), ("NB", int(nblocks)),
            ("BLOCK", int(block_size)), ("BLOCK_BYTES", int(block_bytes)),
            ("BITS", int(bits)), ("SHIFT", int(shift)),
            ("STATE_MASK", (1 << int(trellis_depth)) - 1),
            ("TABLE_SIZE", 1 << int(table_q)),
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
    "cptc_decode_mlx",
    "cptc_decode_yaqa_mlx",
    "cptc_gemv_mlx",
    "hadamard_mlx",
]
