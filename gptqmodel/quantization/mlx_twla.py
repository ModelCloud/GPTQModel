# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for TWLA ternary linear inference."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx


# One group per token makes the fused kernel cheap; with many groups its
# per-group loop only pays off for very short batches.
TWLA_GEMV_MAX_TOKENS = 16
TWLA_GEMV_MAX_TOKENS_SINGLE = 48
_GEMV_THREADS = 128
_GEMV_LANES = 16


@lru_cache(maxsize=1)
def _twla_gemv_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_twla_gemv",
        input_names=["x", "qweight", "scales", "shifts", "xsum", "bias"],
        output_names=["output"],
        source=r"""
            uint tid = thread_position_in_grid.x;
            uint lane = tid % LANES;
            uint col = tid / LANES;
            if (col >= N) return;
            float acc[T] = {};
            if (SINGLE) {
                for (uint k = lane; k < K; k += LANES) {
                    uint shift = (k & 15u) * 2u;
                    float trit = float(
                        (uint(qweight[ulong(k >> 4u) * N + col]) >> shift) & 3u
                    ) - 1.0f;
                    for (uint t = 0u; t < T; ++t) {
                        acc[t] = metal::fma(trit, x[ulong(t) * K + k], acc[t]);
                    }
                }
            } else {
                for (uint g = lane; g < G; g += LANES) {
                    float dot[T] = {};
                    uint start = g * GS;
                    uint end = start + GS > K ? K : start + GS;
                    for (uint k = start; k < end; ++k) {
                        uint shift = (k & 15u) * 2u;
                        float trit = float(
                            (uint(qweight[ulong(k >> 4u) * N + col]) >> shift) & 3u
                        ) - 1.0f;
                        for (uint t = 0u; t < T; ++t) {
                            dot[t] = metal::fma(trit, x[ulong(t) * K + k], dot[t]);
                        }
                    }
                    for (uint t = 0u; t < T; ++t) {
                        acc[t] = metal::fma(
                            scales[ulong(g) * N + col],
                            dot[t],
                            metal::fma(
                                shifts[ulong(g) * N + col],
                                xsum[ulong(t) * G + g],
                                acc[t]
                            )
                        );
                    }
                }
            }
            for (uint stride = 1u; stride < LANES; stride <<= 1u) {
                for (uint t = 0u; t < T; ++t) {
                    acc[t] += simd_shuffle_xor(acc[t], ushort(stride));
                }
            }
            if (lane != 0u) return;
            if (SINGLE) {
                for (uint t = 0u; t < T; ++t) {
                    acc[t] = metal::fma(
                        scales[col], acc[t],
                        shifts[col] * xsum[ulong(t) * G]
                    );
                }
            }
            for (uint t = 0u; t < T; ++t) {
                float value = acc[t];
                if (HAS_BIAS) value += bias[col];
                output[ulong(t) * N + col] = value;
            }
        """,
    )


def twla_gemv_mlx(
    x,
    qweight,
    scales,
    shifts,
    *,
    group_size,
    in_features,
    out_features,
    bias=None,
):
    """Fuse TWLA ternary decode with a short-token dot product.

    A SIMD group shares one output column: each lane decodes one strided slice
    of the packed trits, the group reduces the per-group partial sums, and only
    lane 0 applies the group scale and shift. The dense weight is never built.
    """
    rows = x.shape[0]
    if x.ndim != 2 or x.shape[1] != in_features:
        raise ValueError("TWLA GEMV input does not match the layer width")
    limit = (
        TWLA_GEMV_MAX_TOKENS_SINGLE if group_size is None or group_size <= 0
        else TWLA_GEMV_MAX_TOKENS
    )
    if not 1 <= rows <= limit:
        raise ValueError(
            f"TWLA GEMV handles one to {limit} tokens for this group size"
        )
    if x.dtype != mx.float32:
        raise ValueError("TWLA GEMV needs float32 activations")
    if qweight.dtype != mx.int32:
        raise ValueError("TWLA GEMV needs int32 packed ternary words")
    if in_features % 16:
        raise ValueError("TWLA GEMV input width must be divisible by 16")
    if qweight.shape != (in_features // 16, out_features):
        raise ValueError("TWLA GEMV packed weight does not match the layer geometry")

    if group_size is None or group_size <= 0:
        width = int(in_features)
        groups = 1
    else:
        width = int(group_size)
        groups = (int(in_features) + width - 1) // width
    if scales.shape != (groups, out_features) or shifts.shape != (groups, out_features):
        raise ValueError("TWLA GEMV group metadata does not match the layer geometry")

    xsum = mx.stack(
        [
            x[:, g * width : min((g + 1) * width, in_features)].sum(axis=1)
            for g in range(groups)
        ],
        axis=1,
    ).astype(mx.float32)

    return _twla_gemv_kernel()(
        inputs=[
            x,
            qweight,
            scales,
            shifts,
            xsum,
            bias if bias is not None else x,
        ],
        template=[
            ("N", int(out_features)),
            ("K", int(in_features)),
            ("T", int(rows)),
            ("G", int(groups)),
            ("GS", int(width)),
            ("HAS_BIAS", bias is not None),
            ("SINGLE", bool(groups == 1)),
            ("LANES", int(_GEMV_LANES)),
        ],
        grid=(
            ((int(out_features) * _GEMV_LANES + _GEMV_THREADS - 1) // _GEMV_THREADS)
            * _GEMV_THREADS,
            1,
            1,
        ),
        threadgroup=(_GEMV_THREADS, 1, 1),
        output_shapes=[(rows, int(out_features))],
        output_dtypes=[mx.float32],
    )[0]


__all__ = [
    "TWLA_GEMV_MAX_TOKENS",
    "TWLA_GEMV_MAX_TOKENS_SINGLE",
    "twla_gemv_mlx",
]
