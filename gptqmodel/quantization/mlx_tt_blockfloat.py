# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MLX/Metal decode for Tenstorrent block-float (``bf4_b`` / ``bf8_b``) weights.

The storage format is one int8 exponent per 16 values plus packed mantissa
codes.  A value is ``(code - offset) / levels * 2**exponent`` where ``levels``
is ``2**stored_mantissa_bits`` and ``offset`` is ``2 * levels - 1``.  The
packing is the one in :mod:`gptqmodel.utils.tt_blockfloat_quant`.
"""

from __future__ import annotations

import mlx.core as mx


BLOCKFLOAT_BLOCK = 16
# The fused kernel stays ahead of a decoded weight up to these row counts;
# 8-bit codes decode cheaply, so their window is narrower.
GEMV_MAX_TOKENS = 16
GEMV_MAX_TOKENS_BY_BITS = {4: 48, 8: 16}
_GEMV_LANES = 4
_GEMV_THREADS = 256

_MANTISSA_BITS = {2: 0, 4: 2, 8: 6}


def gemv_max_tokens(bits):
    return GEMV_MAX_TOKENS_BY_BITS.get(int(bits), GEMV_MAX_TOKENS)


def _levels(bits: int) -> int:
    try:
        return 1 << _MANTISSA_BITS[int(bits)]
    except KeyError:
        raise ValueError(
            f"no Tenstorrent block-float format at {bits!r} bits; "
            "supported widths are 2, 4 and 8"
        ) from None


def unpack_codes(packed, bits: int, shape):
    """Expand the packed mantissa stream to one ``uint8`` code per value."""

    _levels(bits)
    flat = packed.reshape(-1).astype(mx.uint32)
    if bits == 2:
        values = mx.stack(
            [flat & 3, (flat >> 2) & 3, (flat >> 4) & 3, (flat >> 6) & 3],
            axis=1,
        ).reshape(-1)
    elif bits == 4:
        values = mx.stack([flat & 0x0F, (flat >> 4) & 0x0F], axis=1).reshape(-1)
    else:
        values = flat
    count = int(shape[0]) * int(shape[1])
    return values[:count].reshape(tuple(int(v) for v in shape)).astype(mx.uint8)


def decode_weight(packed, exponents, bits: int, *, shape, block: int = BLOCKFLOAT_BLOCK,
                  block_axis: str = "in"):
    """Rebuild the FP32 logical ``[out, in]`` weight from codes and exponents."""

    if block_axis not in ("in", "out"):
        raise ValueError(f"block_axis must be 'in' or 'out', got {block_axis!r}")
    if int(shape[1]) % int(block):
        raise ValueError(
            f"stored width {shape[1]} must be a multiple of the block size {block}"
        )
    levels = _levels(bits)
    offset = 2 * levels - 1
    codes = unpack_codes(packed, bits, shape)
    rows, columns = int(shape[0]), int(shape[1])
    blocked = codes.astype(mx.float32).reshape(rows, columns // block, block)
    scale = mx.exp(exponents.astype(mx.float32) * 0.6931471805599453)[..., None]
    weight = (blocked - float(offset)) * (1.0 / levels) * scale
    weight = weight.reshape(rows, columns)
    if block_axis == "out":
        weight = weight.T
    return weight.astype(mx.float32)


_GEMV_SOURCE = r"""
    uint tid = thread_position_in_grid.x;
    uint lane = tid & 3u;
    uint column = tid >> 2u;
    if (column >= N) return;
    float acc[M] = {};
    for (uint block = lane; block < KT; block += 4u) {
        float scale = metal::exp2(float(exponents[column * KT + block]));
        for (uint i = 0u; i < 16u; ++i) {
            uint index = column * K + block * 16u + i;
            uint code;
            if (BITS == 8) {
                code = uint(codes[index]);
            } else if (BITS == 4) {
                uint byte = uint(codes[index >> 1]);
                code = (index & 1u) ? (byte >> 4u) : (byte & 15u);
            } else {
                uint byte = uint(codes[index >> 2]);
                code = (byte >> (2u * (index & 3u))) & 3u;
            }
            float value = (float(code) - params[0]) * params[1] * scale;
            uint col = block * 16u + i;
            for (uint m = 0u; m < M; ++m) {
                acc[m] = metal::fma(value, x[m * K + col], acc[m]);
            }
        }
    }
    for (uint stride = 1u; stride < 4u; stride <<= 1u) {
        for (uint m = 0u; m < M; ++m) {
            acc[m] += simd_shuffle_xor(acc[m], ushort(stride));
        }
    }
    if (lane == 0u) {
        for (uint m = 0u; m < M; ++m) {
            output[m * N + column] = acc[m];
        }
    }
"""


def _gemv_kernel(bits: int):
    return mx.fast.metal_kernel(
        name=f"gptqmodel_tt_blockfloat_gemv_b{bits}",
        input_names=["x", "codes", "exponents", "params"],
        output_names=["output"],
        source=_GEMV_SOURCE,
    )


def blockfloat_gemv_mlx(x, codes, exponents, *, bits, in_features, out_features,
                        block: int = BLOCKFLOAT_BLOCK):
    """Fuse block-float decode with a short-token dot product on Metal."""

    if block != BLOCKFLOAT_BLOCK:
        raise ValueError("the fused GEMV reads one exponent per 16 values")
    rows = x.shape[0]
    total = (
        (out_features * _GEMV_LANES + _GEMV_THREADS - 1) // _GEMV_THREADS
    ) * _GEMV_THREADS
    levels = _levels(bits)
    offset = 2 * levels - 1
    return _gemv_kernel(bits)(
        inputs=[
            x,
            codes,
            exponents,
            mx.array([float(offset), 1.0 / levels], dtype=mx.float32),
        ],
        template=[
            ("M", int(rows)),
            ("K", int(in_features)),
            ("N", int(out_features)),
            ("KT", int(in_features) // BLOCKFLOAT_BLOCK),
            ("BITS", int(bits)),
        ],
        grid=(total, 1, 1),
        threadgroup=(_GEMV_THREADS, 1, 1),
        output_shapes=[(rows, out_features)],
        output_dtypes=[mx.float32],
    )[0]


__all__ = [
    "BLOCKFLOAT_BLOCK",
    "GEMV_MAX_TOKENS",
    "GEMV_MAX_TOKENS_BY_BITS",
    "gemv_max_tokens",
    "blockfloat_gemv_mlx",
    "decode_weight",
    "unpack_codes",
]
