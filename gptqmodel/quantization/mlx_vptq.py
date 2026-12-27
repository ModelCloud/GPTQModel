# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MLX/Metal decode for VPTQ codebook checkpoints."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx


def unpack_indices(packed, index_bits, num_elements, *, res_bits=0):
    """Inverse of VPTQ's 32-bit packed index stream."""
    total_bits = index_bits + res_bits
    bit_offsets = mx.arange(num_elements, dtype=mx.int64) * total_bits
    word_offsets = bit_offsets // 32
    shifts = bit_offsets % 32
    last = packed.shape[-1] - 1
    lower = mx.take(packed, word_offsets, axis=-1).astype(mx.int64) & 0xFFFFFFFF
    upper = mx.take(
        packed, mx.minimum(word_offsets + 1, last), axis=-1,
    ).astype(mx.int64) & 0xFFFFFFFF
    merged = lower | (upper << 32)
    merged = (merged >> shifts) & ((1 << total_bits) - 1)
    indices = merged & ((1 << index_bits) - 1)
    if res_bits > 0:
        return indices, (merged >> index_bits) & ((1 << res_bits) - 1)
    return indices, None


def _select(centroids, indices, group_num, num_centroids, num_indices, group_size, vector_len):
    flat = centroids.reshape(group_num * num_centroids, vector_len).astype(mx.float32)
    offsets = mx.arange(group_num, dtype=mx.int32)[:, None] * num_centroids
    selected = mx.take(flat, indices.reshape(group_num, -1) + offsets, axis=0)
    selected = selected.reshape(group_num, num_indices, group_size, vector_len)
    selected = selected.transpose(0, 1, 3, 2)
    return selected.reshape(group_num, -1, group_size).transpose(1, 0, 2).reshape(
        -1, group_num * group_size,
    )


def decode_weight(
    indices,
    centroids,
    *,
    group_num,
    num_centroids,
    num_indices,
    group_size,
    vector_len,
    index_bits,
    in_features,
    row_padding=0,
    res_centroids=None,
    num_res_centroids=0,
    res_index_bits=0,
    outlier_centroids=None,
    outlier_indices=None,
    outlier_num_centroids=0,
    outlier_num_indices=0,
    outlier_size=0,
    outlier_vector_len=0,
    outlier_row_padding=0,
    inverse_perm=None,
    weight_scale=None,
    weight_bias=None,
    norm_dim=0,
):
    """Rebuild the dense VPTQ weight from its codebooks and packed indices."""
    index, res_index = unpack_indices(
        indices, index_bits, group_size, res_bits=res_index_bits,
    )
    weight = _select(
        centroids, index, group_num, num_centroids, num_indices,
        group_size, vector_len,
    )
    if res_centroids is not None:
        weight = weight + _select(
            res_centroids, res_index, group_num, num_res_centroids,
            num_indices, group_size, vector_len,
        )
    if row_padding:
        weight = weight[:-row_padding]
    if outlier_centroids is not None:
        outlier_weight = _select(
            outlier_centroids, outlier_indices.astype(mx.int64), 1,
            outlier_num_centroids, outlier_num_indices, outlier_size,
            outlier_vector_len,
        )
        if outlier_row_padding:
            outlier_weight = outlier_weight[:-outlier_row_padding]
        weight = mx.concatenate((outlier_weight, weight), axis=1)
    weight = weight[:, :in_features]
    if inverse_perm is not None:
        weight = mx.take(weight, inverse_perm.astype(mx.int32), axis=1)
    if weight_scale is not None:
        weight = weight.astype(mx.float32)
        weight_scale = weight_scale.astype(mx.float32)
        weight_bias = weight_bias.astype(mx.float32)
        if norm_dim == 0:
            weight = weight * weight_scale[None, :] + weight_bias[None, :]
        else:
            weight = weight * weight_scale[:, None] + weight_bias[:, None]
    return weight.astype(mx.float32)


# The fused kernel decodes codes in registers, so it stays ahead of a decoded
# weight multiply up to these row counts on an M5 Ultra.
VPTQ_GEMV_MAX_TOKENS = 48
_GEMV_THREADS = 128
_GEMV_LANES = 32


@lru_cache(maxsize=1)
def _vptq_gemv_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_vptq_gemv",
        input_names=[
            "x", "indices", "centroids", "res_centroids",
            "outlier_centroids", "outlier_indices", "inv_perm",
            "norm_scale", "norm_bias", "bias_dot", "xsum", "bias",
        ],
        output_names=["output"],
        source=r"""
            uint tid = thread_position_in_grid.x;
            uint lane = tid % LANES;
            uint row = tid / LANES;
            if (row >= N) return;
            uint j = row / V;
            uint v = row - j * V;
            float acc[T] = {};
            for (uint c = lane; c < K; c += LANES) {
                uint d = HAS_PERM ? uint(inv_perm[c]) : c;
                float value = 0.0f;
                if (HAS_OUTLIER && d < OS) {
                    uint jo = row / OV;
                    uint ov = row - jo * OV;
                    uint code = uint(outlier_indices[ulong(jo) * OS + d]);
                    value = float(outlier_centroids[ulong(code) * OV + ov]);
                } else {
                    uint dd = d - OS;
                    uint g = dd / GS;
                    uint i = dd - g * GS;
                    ulong bit = ulong(i) * ulong(IB + RB);
                    uint word = uint(bit >> 5u);
                    uint shift = uint(bit & 31u);
                    ulong base = (ulong(g) * J + ulong(j)) * W + ulong(word);
                    ulong merged = ulong(uint(indices[base]));
                    if (shift + IB + RB > 32u && word + 1u < W) {
                        merged |= ulong(uint(indices[base + 1u])) << 32u;
                    }
                    uint code = uint((merged >> shift) & ((1u << IB) - 1u));
                    value = float(centroids[(ulong(g) * C + ulong(code)) * V + v]);
                    if (HAS_RES) {
                        uint res = uint((merged >> (shift + IB)) & ((1u << RB) - 1u));
                        value += float(
                            res_centroids[(ulong(g) * R + ulong(res)) * V + v]
                        );
                    }
                }
                for (uint t = 0u; t < T; ++t) {
                    acc[t] = metal::fma(value, x[ulong(t) * K + c], acc[t]);
                }
            }
            for (uint stride = 1u; stride < LANES; stride <<= 1u) {
                for (uint t = 0u; t < T; ++t) {
                    acc[t] += simd_shuffle_xor(acc[t], ushort(stride));
                }
            }
            if (lane != 0u) return;
            for (uint t = 0u; t < T; ++t) {
                float value = acc[t];
                if (NORM == 1) {
                    value = value * norm_scale[row] + norm_bias[row] * xsum[t];
                } else if (NORM == 2) {
                    value += bias_dot[t];
                }
                if (HAS_BIAS) value += bias[row];
                output[ulong(t) * N + row] = value;
            }
        """,
    )


def vptq_gemv_mlx(
    x,
    indices,
    centroids,
    *,
    group_num,
    num_centroids,
    num_indices,
    group_size,
    vector_len,
    index_bits,
    in_features,
    out_features,
    row_padding=0,
    res_centroids=None,
    num_res_centroids=0,
    res_index_bits=0,
    outlier_centroids=None,
    outlier_indices=None,
    outlier_num_centroids=0,
    outlier_num_indices=0,
    outlier_size=0,
    outlier_vector_len=0,
    outlier_row_padding=0,
    inverse_perm=None,
    weight_scale=None,
    weight_bias=None,
    norm_dim=0,
    bias=None,
):
    """Fuse VPTQ codebook decode with a short-token dot product.

    A SIMD group shares one output row: each lane walks a strided slice of the
    input width, unpacks the shared 32-bit index words, reads only the codebook
    lane that row needs, and the group reduces the partial sums. The dense
    weight is never materialized.
    """
    rows = x.shape[0]
    if x.ndim != 2 or x.shape[1] != in_features:
        raise ValueError("VPTQ GEMV input does not match the layer width")
    if not 1 <= rows <= VPTQ_GEMV_MAX_TOKENS:
        raise ValueError(
            f"VPTQ GEMV handles one to {VPTQ_GEMV_MAX_TOKENS} tokens"
        )
    if x.dtype != mx.float32:
        raise ValueError("VPTQ GEMV needs float32 activations")
    if centroids.dtype != mx.float16:
        raise ValueError("VPTQ GEMV needs float16 codebooks")
    if num_indices * vector_len - row_padding != out_features:
        raise ValueError("VPTQ GEMV main codebook does not match the output width")
    if index_bits <= 0 or index_bits >= 32 or res_index_bits >= 32:
        raise ValueError("VPTQ GEMV index widths are unsupported")
    if index_bits + res_index_bits > 32:
        raise ValueError("VPTQ GEMV index streams must fit a 32-bit word")
    words = indices.shape[-1]

    has_res = res_centroids is not None
    if has_res:
        if num_res_centroids <= 0 or res_index_bits <= 0:
            raise ValueError("VPTQ GEMV residual state is incomplete")
    else:
        num_res_centroids = 0

    has_outlier = outlier_centroids is not None
    if has_outlier:
        if outlier_indices is None or outlier_size <= 0 or outlier_num_indices <= 0:
            raise ValueError("VPTQ GEMV outlier state is incomplete")
        if outlier_num_indices * outlier_vector_len - outlier_row_padding != out_features:
            raise ValueError("VPTQ GEMV outlier codebook does not match the output width")
    else:
        outlier_size = 0

    has_perm = inverse_perm is not None
    if has_perm and inverse_perm.size != in_features:
        raise ValueError("VPTQ GEMV permutation does not match the input width")

    if (weight_scale is None) != (weight_bias is None):
        raise ValueError("VPTQ GEMV norm state is incomplete")

    norm_mode = 0
    bias_dot = x
    xsum = x
    norm_scale = x
    norm_bias = x
    if weight_scale is not None:
        if norm_dim == 0:
            scale = weight_scale.astype(mx.float32)
            col_bias = weight_bias.astype(mx.float32)
            bias_dot = (x * col_bias[None, :]).sum(axis=1).astype(mx.float32)
            x = (x * scale[None, :]).astype(mx.float32)
            norm_mode = 2
        else:
            norm_scale = weight_scale.astype(mx.float32)
            norm_bias = weight_bias.astype(mx.float32)
            xsum = x.sum(axis=1).astype(mx.float32)
            norm_mode = 1

    return _vptq_gemv_kernel()(
        inputs=[
            x,
            indices,
            centroids,
            res_centroids if has_res else centroids,
            outlier_centroids if has_outlier else centroids,
            outlier_indices if has_outlier else indices,
            inverse_perm if has_perm else indices,
            norm_scale,
            norm_bias,
            bias_dot,
            xsum,
            bias if bias is not None else x,
        ],
        template=[
            ("N", int(out_features)),
            ("K", int(in_features)),
            ("T", int(rows)),
            ("V", int(vector_len)),
            ("J", int(num_indices)),
            ("C", int(num_centroids)),
            ("GS", int(group_size)),
            ("W", int(words)),
            ("IB", int(index_bits)),
            ("RB", int(res_index_bits)),
            ("R", int(num_res_centroids)),
            ("OS", int(outlier_size)),
            ("OV", int(outlier_vector_len)),
            ("NORM", int(norm_mode)),
            ("HAS_RES", bool(has_res)),
            ("HAS_OUTLIER", bool(has_outlier)),
            ("HAS_PERM", bool(has_perm)),
            ("HAS_BIAS", bias is not None),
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


__all__ = ["VPTQ_GEMV_MAX_TOKENS", "decode_weight", "unpack_indices", "vptq_gemv_mlx"]
