# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tenstorrent block-float inference on MLX Metal."""

from __future__ import annotations

import mlx.core as mx
from mlx import nn

from ...quantization.mlx_tt_blockfloat import (
    BLOCKFLOAT_BLOCK,
    blockfloat_gemv_mlx,
    decode_weight,
    gemv_max_tokens,
    unpack_codes,
)


def _packed_row_bytes(width: int, bits: int) -> int:
    if bits == 2:
        return (width + 3) // 4
    if bits == 4:
        return (width + 1) // 2
    if bits == 8:
        return width
    raise ValueError(f"unsupported block-float width {bits!r}")


class MlxTTBlockfloatLinear(nn.Module):
    """Decode ``bf4_b`` / ``bf8_b`` codes and multiply them on Metal."""

    def __init__(
        self,
        in_features,
        out_features,
        codes,
        exponents,
        code_shape,
        *,
        bits,
        block=BLOCKFLOAT_BLOCK,
        block_axis="in",
        bias=None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("TT block-float needs positive input and output features")
        if block_axis not in ("in", "out"):
            raise ValueError(f"block_axis must be 'in' or 'out', got {block_axis!r}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bits = int(bits)
        self.block = int(block)
        self.block_axis = block_axis
        self.code_shape = tuple(int(v) for v in code_shape)
        self.codes = mx.array(codes).astype(mx.uint8)
        self.exponents = mx.array(exponents).astype(mx.int8)
        if bias is not None:
            if bias.shape != (self.out_features,):
                raise ValueError("TT block-float bias does not match the output width")
            self.bias = mx.array(bias).astype(mx.float32)
        self.freeze()

    def _weight(self):
        return decode_weight(
            self.codes,
            self.exponents,
            self.bits,
            shape=self.code_shape,
            block=self.block,
            block_axis=self.block_axis,
        )

    def _linear(self, flat):
        rows = flat.shape[0]
        if (
            rows <= gemv_max_tokens(self.bits)
            and self.block_axis == "in"
            and self.block == BLOCKFLOAT_BLOCK
        ):
            return blockfloat_gemv_mlx(
                flat,
                self.codes,
                self.exponents,
                bits=self.bits,
                in_features=self.in_features,
                out_features=self.out_features,
                block=self.block,
            )
        return mx.matmul(flat, self._weight().T)

    def __call__(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"TT block-float expected input width {self.in_features}, got {x.shape[-1]}"
            )
        output_shape = (*x.shape[:-1], self.out_features)
        if x.size == 0:
            return mx.zeros(output_shape, dtype=x.dtype)
        if x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError(f"Unsupported TT block-float activation dtype: {x.dtype}")
        original_dtype = x.dtype
        rows = x.size // self.in_features
        flat = x.reshape(rows, self.in_features).astype(mx.float32)
        output = self._linear(flat)
        if "bias" in self:
            output = output + self.bias
        return output.reshape(output_shape).astype(original_dtype)


class MlxTTBlockfloatEmbedding(nn.Module):
    """Gather and decode a block-float embedding table on Metal."""

    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        codes,
        exponents,
        code_shape,
        *,
        bits,
        block=BLOCKFLOAT_BLOCK,
        block_axis="in",
        dtype=mx.float32,
    ):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.bits = int(bits)
        self.block = int(block)
        self.block_axis = block_axis
        self.code_shape = tuple(int(v) for v in code_shape)
        self.output_dtype = dtype
        self.codes = mx.array(codes).astype(mx.uint8)
        self.exponents = mx.array(exponents).astype(mx.int8)
        self.freeze()

    def _weight(self):
        return decode_weight(
            self.codes,
            self.exponents,
            self.bits,
            shape=self.code_shape,
            block=self.block,
            block_axis=self.block_axis,
        )

    def _gather(self, ids):
        rows = ids.size
        if rows == 0:
            return mx.zeros((*ids.shape, self.embedding_dim), dtype=self.output_dtype)
        flat = ids.reshape(-1).astype(mx.int32)
        stride = _packed_row_bytes(self.embedding_dim, self.bits)
        if self.block_axis == "in" and self.code_shape[0] == self.num_embeddings:
            packed = self.codes.reshape(self.num_embeddings, stride)
            selected = mx.take(packed, flat, axis=0)
            exponents = mx.take(self.exponents, flat, axis=0)
            codes = unpack_codes(selected, self.bits, (rows, self.embedding_dim))
            levels = 1 << (0 if self.bits == 2 else 2 if self.bits == 4 else 6)
            offset = 2 * levels - 1
            blocked = codes.astype(mx.float32).reshape(
                rows, self.embedding_dim // self.block, self.block
            )
            scale = mx.exp(exponents.astype(mx.float32) * 0.6931471805599453)[..., None]
            values = (blocked - float(offset)) * (1.0 / levels) * scale
            values = values.reshape(rows, self.embedding_dim)
        else:
            values = mx.take(self._weight(), flat, axis=0)
        return values.reshape(*ids.shape, self.embedding_dim).astype(self.output_dtype)

    def __call__(self, input_ids):
        if input_ids.dtype not in (mx.int32, mx.int64, mx.uint32):
            raise ValueError("TT block-float embedding ids must be integers")
        return self._gather(input_ids)

    def as_linear(self, x):
        if x.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"TT block-float tied head expected width {self.embedding_dim}, "
                f"got {x.shape[-1]}"
            )
        output_shape = (*x.shape[:-1], self.num_embeddings)
        if x.size == 0:
            return mx.zeros(output_shape, dtype=x.dtype)
        original_dtype = x.dtype
        rows = x.size // self.embedding_dim
        flat = x.reshape(rows, self.embedding_dim).astype(mx.float32)
        if (
            rows <= gemv_max_tokens(self.bits)
            and self.block_axis == "in"
            and self.block == BLOCKFLOAT_BLOCK
        ):
            output = blockfloat_gemv_mlx(
                flat,
                self.codes,
                self.exponents,
                bits=self.bits,
                in_features=self.embedding_dim,
                out_features=self.num_embeddings,
                block=self.block,
            )
        else:
            output = mx.matmul(flat, self._weight().T)
        return output.reshape(output_shape).astype(original_dtype)


__all__ = ["MlxTTBlockfloatEmbedding", "MlxTTBlockfloatLinear"]
