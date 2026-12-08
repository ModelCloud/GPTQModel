# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MLX/Metal decode for VPTQ codebook checkpoints."""

from __future__ import annotations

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


__all__ = ["decode_weight", "unpack_indices"]
