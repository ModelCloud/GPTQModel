# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MLX/Metal decode for the EXL3 Q4NX and R4NX trellis codebooks.

Q4NX and R4NX share one packing: each 16x16 tile stores 64 ``kv``-bit state
fields, and a state is the ``32 - kv`` bit window ending at its field. The
codebooks differ only in how a state maps to four weights.
"""

from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx


Q4NX_MULTIPLIER = 0x83DCD12D
R4NX_MULTIPLIER = 0xBC707477
Q4NX_ALPHA = 1.0 / math.sqrt(42.5)
R4NX_ALPHA = 7.0 / 512.0
_UINT32_MASK = 0xFFFFFFFF
_STEPS = 64
# The fused GEMV walks the trellis directly, so it beats a decoded weight
# multiply up to roughly 56 rows on an M5 Ultra; 48 keeps a margin.
GEMV_MAX_TOKENS = 48
_GEMV_LANES = 4
_GEMV_THREADS = 256


def _perm_values():
    perm = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2
        r1 = r0 + 1
        r2 = r0 + 8
        r3 = r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        perm[t * 8 + 0] = r0 * 16 + c0
        perm[t * 8 + 1] = r1 * 16 + c0
        perm[t * 8 + 2] = r2 * 16 + c0
        perm[t * 8 + 3] = r3 * 16 + c0
        perm[t * 8 + 4] = r0 * 16 + c1
        perm[t * 8 + 5] = r1 * 16 + c1
        perm[t * 8 + 6] = r2 * 16 + c1
        perm[t * 8 + 7] = r3 * 16 + c1
    return perm


def _inverse_perm(perm):
    inv = [0] * len(perm)
    for index, value in enumerate(perm):
        inv[value] = index
    return inv


def unpack_states(packed, kv):
    """Read the 64 zero-prefixed trellis states from each packed tile."""
    halves = packed.astype(mx.int64) & 0xFFFF
    words = halves[..., 0::2] | (halves[..., 1::2] << 16)
    end = kv * mx.arange(1, _STEPS + 1, dtype=mx.int64)
    index = (end - 1) // 32
    shift = 32 * (index + 1) - end
    previous = mx.where(
        index > 0,
        mx.take(words, mx.maximum(index - 1, 0), axis=-1),
        0,
    )
    window = (previous << 32) | mx.take(words, index, axis=-1)
    return (window >> shift) & ((1 << (32 - kv)) - 1)


def decode_q4nx_states(states):
    """Decode each Q4NX state to four normalized weights in fragment order."""
    product = states.astype(mx.int64) * Q4NX_MULTIPLIER
    shifts = mx.arange(0, 32, 8, dtype=mx.int64)
    octets = product[..., None] >> shifts
    values = ((octets >> 4) & 15) + (octets & 15) - 15
    return values.reshape(*values.shape[:-2], -1).astype(mx.float32) * Q4NX_ALPHA


def decode_r4nx_states(states):
    """Decode each R4NX state to four signed-byte weights in fragment order."""
    product = (states.astype(mx.int64) * R4NX_MULTIPLIER) & _UINT32_MASK
    shifts = mx.arange(0, 32, 8, dtype=mx.int64)
    octets = (product[..., None] >> shifts) & 0xFF
    levels = mx.where(octets < 128, octets, octets - 256)
    return levels.astype(mx.float32) * R4NX_ALPHA


def decode_inner_weight(trellis, kv, *, codebook):
    """Return the FP32 inner weight for a whole packed trellis."""
    states = unpack_states(trellis, kv)
    if codebook == "r4nx":
        decoded = decode_r4nx_states(states)
        decoded = decoded.reshape(*decoded.shape[:-2], -1)
    elif codebook == "q4nx":
        decoded = decode_q4nx_states(states)
    else:
        raise ValueError(f"Unsupported Q4NX-family codebook: {codebook}")

    inverse = mx.array(_inverse_perm(_perm_values()), dtype=mx.int32)
    decoded = mx.take(decoded, inverse, axis=-1)
    tiles_k, tiles_n = decoded.shape[:2]
    inner = decoded.reshape(tiles_k, tiles_n, 16, 16)
    inner = inner.transpose(0, 2, 1, 3).reshape(tiles_k * 16, tiles_n * 16)
    return inner.astype(mx.float32)


_GEMV_HEADER = r"""
    inline uint exl3_q4nx_word(const device short* trellis, ulong index) {
        return uint(as_type<ushort>(trellis[2ul * index]))
            | (uint(as_type<ushort>(trellis[2ul * index + 1ul])) << 16);
    }
"""


_GEMV_SOURCE = r"""
    uint tid = thread_position_in_grid.x;
    uint lane = tid & 3u;
    uint column = tid >> 2u;
    if (column >= N) return;
    uint tile_n = column / 16u;
    uint ni = column & 15u;
    float acc[M] = {};
    for (uint tile_k = lane; tile_k < KT; tile_k += 4u) {
        // `WORDS` counts int16 halfwords; a tile base is a uint32 word index.
        ulong base = (ulong(tile_k) * NT + tile_n) * (WORDS / 2u);
        for (uint ki = 0u; ki < 16u; ++ki) {
            uint t = uint(perm[ki * 16u + ni]);
            uint step = t >> 2u;
            uint level = t & 3u;
            uint end = KV * (step + 1u);
            uint index = (end - 1u) / 32u;
            uint shift = 32u * (index + 1u) - end;
            uint word = exl3_q4nx_word(trellis, base + index);
            uint previous = index > 0u
                ? exl3_q4nx_word(trellis, base + index - 1u) : 0u;
            ulong window = (ulong(previous) << 32) | ulong(word);
            uint state = uint((window >> shift) & STATE_MASK);
            uint product = state * multiplier[0];
            uint octet = (product >> (8u * level)) & 0xFFu;
            float value;
            float alpha_value = alpha[0];
            if (R4NX) {
                value = float(int(octet) - (octet >= 128u ? 256 : 0)) * alpha_value;
            } else {
                value = float(int((octet >> 4u) & 15u) + int(octet & 15u) - 15) * alpha_value;
            }
            ulong col = ulong(tile_k) * 16u + ki;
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


@lru_cache(maxsize=2)
def _gemv_kernel(codebook):
    return mx.fast.metal_kernel(
        name=f"gptqmodel_exl3_{codebook}_gemv",
        input_names=["x", "trellis", "perm", "alpha", "multiplier"],
        output_names=["output"],
        header=_GEMV_HEADER,
        source=_GEMV_SOURCE,
    )


def q4nx_gemv_mlx(x, trellis, *, kv, codebook, in_features, out_features):
    """Fuse Q4NX-family trellis decode with a short-token dot product."""
    rows = x.shape[0]
    tiles_k = in_features // 16
    tiles_n = trellis.shape[1]
    total = ((out_features * _GEMV_LANES + _GEMV_THREADS - 1) // _GEMV_THREADS) * _GEMV_THREADS
    return _gemv_kernel(codebook)(
        inputs=[
            x,
            trellis,
            _perm_table(),
            mx.array(
                [R4NX_ALPHA if codebook == "r4nx" else Q4NX_ALPHA],
                dtype=mx.float32,
            ),
            mx.array(
                [R4NX_MULTIPLIER if codebook == "r4nx" else Q4NX_MULTIPLIER],
                dtype=mx.uint32,
            ),
        ],
        template=[
            ("M", int(rows)),
            ("K", int(in_features)),
            ("N", int(out_features)),
            ("KT", int(tiles_k)),
            ("NT", int(tiles_n)),
            ("WORDS", int(trellis.shape[-1])),
            ("KV", int(kv)),
            ("STATE_MASK", (1 << (32 - int(kv))) - 1),
            ("R4NX", codebook == "r4nx"),
        ],
        grid=(total, 1, 1),
        threadgroup=(_GEMV_THREADS, 1, 1),
        output_shapes=[(rows, out_features)],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=1)
def _perm_table():
    return mx.array(_inverse_perm(_perm_values()), dtype=mx.uint8)


__all__ = [
    "GEMV_MAX_TOKENS",
    "Q4NX_ALPHA",
    "R4NX_ALPHA",
    "decode_inner_weight",
    "decode_q4nx_states",
    "decode_r4nx_states",
    "q4nx_gemv_mlx",
    "unpack_states",
]
