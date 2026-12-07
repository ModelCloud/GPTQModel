# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPTC packed linear inference on MLX Metal."""

from __future__ import annotations

import mlx.core as mx
from mlx import nn

from ...quantization.mlx_cptc import (
    GEMV_MAX_TOKENS,
    cptc_decode_mlx,
    cptc_gemv_mlx,
)


_PREFILL_ROWS = 512


class MlxCPTCLinear(nn.Module):
    """Decode CPTC E2M5 trellis blocks inside Metal."""

    def __init__(
        self,
        in_features,
        out_features,
        packed,
        table,
        coefficients,
        scales,
        *,
        bits,
        trellis_depth,
        table_q,
        block_size,
        bias=None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("CPTC needs positive input and output features")
        if packed.ndim != 3:
            raise ValueError("CPTC packed weights must have shape [out, blocks, bytes]")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bits = int(bits)
        self.trellis_depth = int(trellis_depth)
        self.table_q = int(table_q)
        self.block_size = int(block_size)
        self.packed = mx.array(packed).astype(mx.uint8)
        self.table = mx.array(table).astype(mx.uint8)
        self.coefficients = mx.array(coefficients).astype(mx.int32)
        self.scales = mx.array(scales).astype(mx.float32)
        if bias is not None:
            if bias.shape != (out_features,):
                raise ValueError("CPTC bias does not match the output width")
            self.bias = mx.array(bias).astype(mx.float32)
        self.freeze()

    def _prefill(self, x):
        output = mx.zeros((x.shape[0], self.out_features), dtype=mx.float32)
        for start in range(0, self.out_features, _PREFILL_ROWS):
            end = min(start + _PREFILL_ROWS, self.out_features)
            weight = cptc_decode_mlx(
                self.packed[start:end],
                self.table,
                self.coefficients,
                self.scales[start:end],
                bits=self.bits,
                trellis_depth=self.trellis_depth,
                table_q=self.table_q,
                block_size=self.block_size,
                in_features=self.in_features,
            )
            output[:, start:end] = mx.matmul(x, weight.transpose())
            mx.eval(output)
        return output

    def __call__(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"CPTC expected input width {self.in_features}, got {x.shape[-1]}"
            )
        output_shape = (*x.shape[:-1], self.out_features)
        if x.size == 0:
            return mx.zeros(output_shape, dtype=x.dtype)
        if x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError(f"Unsupported CPTC activation dtype: {x.dtype}")
        original_dtype = x.dtype
        rows = x.size // self.in_features
        main = x.reshape(rows, self.in_features).astype(mx.float32)
        if rows <= GEMV_MAX_TOKENS:
            output = cptc_gemv_mlx(
                main,
                self.packed,
                self.table,
                self.coefficients,
                self.scales,
                bits=self.bits,
                trellis_depth=self.trellis_depth,
                table_q=self.table_q,
                block_size=self.block_size,
                in_features=self.in_features,
                bias=self.bias if "bias" in self else None,
            )
        else:
            output = self._prefill(main)
            if "bias" in self:
                output = output + self.bias
        return output.reshape(output_shape).astype(original_dtype)


__all__ = ["MlxCPTCLinear"]
