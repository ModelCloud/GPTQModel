# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""VPTQ codebook linear inference on MLX Metal."""

from __future__ import annotations

import mlx.core as mx
from mlx import nn

from ...quantization.mlx_vptq import VPTQ_GEMV_MAX_TOKENS, decode_weight, vptq_gemv_mlx


class MlxVPTQLinear(nn.Module):
    """Decode VPTQ codebooks and multiply them on Metal."""

    def __init__(
        self,
        in_features,
        out_features,
        indices,
        centroids,
        *,
        group_num,
        num_centroids,
        num_indices,
        group_size,
        vector_len,
        index_bits,
        row_padding,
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
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("VPTQ needs positive input and output features")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.indices = mx.array(indices).astype(mx.int32)
        self.centroids = mx.array(centroids)
        self.group_num = int(group_num)
        self.num_centroids = int(num_centroids)
        self.num_indices = int(num_indices)
        self.group_size = int(group_size)
        self.vector_len = int(vector_len)
        self.index_bits = int(index_bits)
        self.row_padding = int(row_padding)
        self.num_res_centroids = int(num_res_centroids)
        self.res_index_bits = int(res_index_bits)
        if res_centroids is not None:
            self.res_centroids = mx.array(res_centroids)
        self.outlier_num_centroids = int(outlier_num_centroids)
        self.outlier_num_indices = int(outlier_num_indices)
        self.outlier_size = int(outlier_size)
        self.outlier_vector_len = int(outlier_vector_len)
        self.outlier_row_padding = int(outlier_row_padding)
        if outlier_centroids is not None:
            self.outlier_centroids = mx.array(outlier_centroids)
            self.outlier_indices = mx.array(outlier_indices).astype(mx.int32)
        if inverse_perm is not None:
            self.inverse_perm = mx.array(inverse_perm).astype(mx.int32)
        if weight_scale is not None:
            self.weight_scale = mx.array(weight_scale).astype(mx.float32)
            self.weight_bias = mx.array(weight_bias).astype(mx.float32)
        self.norm_dim = int(norm_dim)
        if bias is not None:
            if bias.shape != (out_features,):
                raise ValueError("VPTQ bias does not match the output width")
            self.bias = mx.array(bias).astype(mx.float32)
        self.freeze()

    def _weight(self):
        return decode_weight(
            self.indices,
            self.centroids,
            group_num=self.group_num,
            num_centroids=self.num_centroids,
            num_indices=self.num_indices,
            group_size=self.group_size,
            vector_len=self.vector_len,
            index_bits=self.index_bits,
            in_features=self.in_features,
            row_padding=self.row_padding,
            res_centroids=getattr(self, "res_centroids", None),
            num_res_centroids=self.num_res_centroids,
            res_index_bits=self.res_index_bits,
            outlier_centroids=getattr(self, "outlier_centroids", None),
            outlier_indices=getattr(self, "outlier_indices", None),
            outlier_num_centroids=self.outlier_num_centroids,
            outlier_num_indices=self.outlier_num_indices,
            outlier_size=self.outlier_size,
            outlier_vector_len=self.outlier_vector_len,
            outlier_row_padding=self.outlier_row_padding,
            inverse_perm=getattr(self, "inverse_perm", None),
            weight_scale=getattr(self, "weight_scale", None),
            weight_bias=getattr(self, "weight_bias", None),
            norm_dim=self.norm_dim,
        )

    def __call__(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"VPTQ expected input width {self.in_features}, got {x.shape[-1]}"
            )
        output_shape = (*x.shape[:-1], self.out_features)
        if x.size == 0:
            return mx.zeros(output_shape, dtype=x.dtype)
        if x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError(f"Unsupported VPTQ activation dtype: {x.dtype}")
        original_dtype = x.dtype
        rows = x.size // self.in_features
        flat = x.reshape(rows, self.in_features).astype(mx.float32)
        if rows <= VPTQ_GEMV_MAX_TOKENS and self.centroids.dtype == mx.float16:
            output = vptq_gemv_mlx(
                flat,
                self.indices,
                self.centroids,
                group_num=self.group_num,
                num_centroids=self.num_centroids,
                num_indices=self.num_indices,
                group_size=self.group_size,
                vector_len=self.vector_len,
                index_bits=self.index_bits,
                in_features=self.in_features,
                out_features=self.out_features,
                row_padding=self.row_padding,
                res_centroids=getattr(self, "res_centroids", None),
                num_res_centroids=self.num_res_centroids,
                res_index_bits=self.res_index_bits,
                outlier_centroids=getattr(self, "outlier_centroids", None),
                outlier_indices=getattr(self, "outlier_indices", None),
                outlier_num_centroids=self.outlier_num_centroids,
                outlier_num_indices=self.outlier_num_indices,
                outlier_size=self.outlier_size,
                outlier_vector_len=self.outlier_vector_len,
                outlier_row_padding=self.outlier_row_padding,
                inverse_perm=getattr(self, "inverse_perm", None),
                weight_scale=getattr(self, "weight_scale", None),
                weight_bias=getattr(self, "weight_bias", None),
                norm_dim=self.norm_dim,
                bias=self.bias if "bias" in self else None,
            )
        else:
            output = mx.matmul(flat, self._weight().transpose())
            if "bias" in self:
                output = output + self.bias
        return output.reshape(output_shape).astype(original_dtype)


__all__ = ["MlxVPTQLinear"]
