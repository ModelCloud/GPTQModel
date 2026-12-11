# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPTC packed linear inference on MLX Metal."""

from __future__ import annotations

from functools import partial

import mlx.core as mx
from mlx import nn

from ...quantization.mlx_cptc import (
    cptc_decode_mlx,
    cptc_decode_yaqa_mlx,
    cptc_gemv_mlx,
    gemv_applies,
    hadamard_mlx,
)
from ...quantization.mlx_native import _accurate_matmul_mlx


# Each tile costs one forced evaluation, so wide layers want wide tiles: a
# 4096-column MLP layer drops from 7.2 ms to 2.6 ms at 128 tokens when the
# tile grows from 512 to 2048 rows. A 2048-row tile holds at most 33 MB.
_PREFILL_ROWS = 2048
# A decoded weight at or below this size (72 Mi values, 288 MB FP32) is cheaper
# to rebuild in one call than through the tiled loop, which evaluates every
# output tile. The cap covers the 56-65 Mi MLP layers of 7-8B models.
_FULL_DECODE_VALUES = 72 * 1024 * 1024


class MlxCPTCLinear(nn.Module):
    """Decode packed CPTC trellis blocks inside Metal."""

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
        yaqa=False,
        input_signs=None,
        output_signs=None,
        tile_rows=1,
        tile_columns=16,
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
        self.yaqa = bool(yaqa)
        self.tile_rows = int(tile_rows)
        self.tile_columns = int(tile_columns)
        if self.yaqa:
            if input_signs is None or output_signs is None:
                raise ValueError("CPTC YAQA needs input and output signs")
            self.input_signs = mx.array(input_signs).astype(mx.float32)
            self.output_signs = mx.array(output_signs).astype(mx.float32)
        self.packed = mx.array(packed).astype(mx.uint8)
        self.table = mx.array(table).astype(mx.int16 if scales is None else mx.uint8)
        self.coefficients = mx.array(coefficients).astype(mx.int32)
        self.scales = None if scales is None else mx.array(scales).astype(mx.float32)
        if bias is not None:
            if bias.shape != (out_features,):
                raise ValueError("CPTC bias does not match the output width")
            self.bias = mx.array(bias).astype(mx.float32)
        self.freeze()

    def _decoded_tiles(self):
        if not self.yaqa:
            return cptc_decode_mlx(
                self.packed,
                self.table,
                self.coefficients,
                self.scales,
                bits=self.bits,
                trellis_depth=self.trellis_depth,
                table_q=self.table_q,
                block_size=self.block_size,
                in_features=self.in_features,
            )
        return cptc_decode_yaqa_mlx(
            self.packed,
            self.table,
            self.coefficients,
            self.scales,
            bits=self.bits,
            trellis_depth=self.trellis_depth,
            table_q=self.table_q,
            block_size=self.block_size,
            in_features=self.in_features,
            out_features=self.out_features,
            tile_rows=self.tile_rows,
            tile_columns=self.tile_columns,
        )

    def _weight(self):
        weight = self._decoded_tiles()
        if not self.yaqa:
            return weight
        rows = hadamard_mlx(weight, transpose=True) * self.input_signs
        return (
            hadamard_mlx(rows.T, transpose=True).T * self.output_signs[:, None]
        )

    def _prefill(self, x):
        compact = self.scales is None or self.scales.ndim == 0
        # Compact codebooks require FP32 accuracy. Bound the decoded
        # weights and residual operands to one row tile for large layers.
        if compact:
            # Without scales, the decoded values are exact BF16 table entries.
            matmul = partial(_accurate_matmul_mlx, right_is_bf16=self.scales is None)
        else:
            matmul = mx.matmul
        if (
            self.in_features * self.out_features <= _FULL_DECODE_VALUES
            and (not compact or self.out_features <= _PREFILL_ROWS)
        ):
            weight = cptc_decode_mlx(
                self.packed,
                self.table,
                self.coefficients,
                self.scales,
                bits=self.bits,
                trellis_depth=self.trellis_depth,
                table_q=self.table_q,
                block_size=self.block_size,
                in_features=self.in_features,
            )
            return matmul(x, weight.transpose())
        output = mx.zeros((x.shape[0], self.out_features), dtype=mx.float32)
        for start in range(0, self.out_features, _PREFILL_ROWS):
            end = min(start + _PREFILL_ROWS, self.out_features)
            weight = cptc_decode_mlx(
                self.packed[start:end],
                self.table,
                self.coefficients,
                self.scales[start:end] if self.scales is not None and self.scales.ndim != 0 else self.scales,
                bits=self.bits,
                trellis_depth=self.trellis_depth,
                table_q=self.table_q,
                block_size=self.block_size,
                in_features=self.in_features,
            )
            output[:, start:end] = matmul(x, weight.transpose())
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
        if self.yaqa:
            rotated = hadamard_mlx(main * self.input_signs)
            weight = self._decoded_tiles()
            output = mx.matmul(rotated, weight.T)
            output = hadamard_mlx(output, transpose=True) * self.output_signs
            if "bias" in self:
                output = output + self.bias
            return output.reshape(output_shape).astype(original_dtype)
        if gemv_applies(rows, self.in_features, self.out_features):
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
