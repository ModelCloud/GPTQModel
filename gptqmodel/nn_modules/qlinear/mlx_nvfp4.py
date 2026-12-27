# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 packed linear inference on MLX Metal."""

from __future__ import annotations

import mlx.core as mx
from mlx import nn

from ...quantization.mlx_nvfp4 import (
    GEMV_MAX_TOKENS,
    nvfp4_decode_mlx,
    nvfp4_gemv_mlx,
)


# Each tile costs one forced evaluation, so wide layers want wide tiles. A
# decoded weight at or below 72 Mi values (288 MB FP32) is cheaper to rebuild
# in one call than through the tiled loop.
_PREFILL_ROWS = 2048
_FULL_DECODE_VALUES = 72 * 1024 * 1024


class MlxNVFP4Linear(nn.Module):
    """Decode NVFP4 E2M1/E4M3 blocks inside Metal."""

    def __init__(
        self,
        in_features,
        out_features,
        weight,
        weight_scale,
        weight_scale_2,
        bias=None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("NVFP4 needs positive input and output features")
        if in_features % 16:
            raise ValueError("NVFP4 input features must be divisible by 16")
        if weight.ndim != 2 or weight.shape != (out_features, in_features // 2):
            raise ValueError("NVFP4 weight does not match the layer geometry")
        if weight_scale.shape != (out_features, in_features // 16):
            raise ValueError("NVFP4 weight_scale does not match the layer geometry")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = mx.array(weight).astype(mx.uint8)
        # The checkpoint stores two nibbles per byte, low nibble first. MLX's
        # native NVFP4 kernel stores eight nibbles per uint32 in the same
        # order, so the packed bytes are a plain little-endian reinterpretation.
        self.weight_words = self.weight.view(mx.uint32)
        self.weight_scale = mx.array(weight_scale).astype(mx.uint8)
        self.weight_scale_2 = mx.array(
            [float(weight_scale_2)], dtype=mx.float32,
        )
        if bias is not None:
            if bias.shape != (out_features,):
                raise ValueError("NVFP4 bias does not match the output width")
            self.bias = mx.array(bias).astype(mx.float32)
        self._native_nvfp4 = None
        self.freeze()

    def _native(self, x):
        """Use MLX's fused NVFP4 Metal matmul with the tensor scale folded in."""
        output = mx.quantized_matmul(
            x * self.weight_scale_2,
            self.weight_words,
            scales=self.weight_scale,
            mode="nvfp4",
            transpose=True,
        )
        if "bias" in self:
            output = output + self.bias
        return output

    def _fallback(self, x):
        if x.shape[0] <= GEMV_MAX_TOKENS:
            return nvfp4_gemv_mlx(
                x,
                self.weight,
                self.weight_scale,
                self.weight_scale_2,
                in_features=self.in_features,
                bias=self.bias if "bias" in self else None,
            )
        output = self._prefill(x)
        if "bias" in self:
            output = output + self.bias
        return output

    def _prefill(self, x):
        if self.in_features * self.out_features <= _FULL_DECODE_VALUES:
            weight = nvfp4_decode_mlx(
                self.weight,
                self.weight_scale,
                self.weight_scale_2,
                in_features=self.in_features,
            )
            return mx.matmul(x, weight.transpose())
        output = mx.zeros((x.shape[0], self.out_features), dtype=mx.float32)
        for start in range(0, self.out_features, _PREFILL_ROWS):
            end = min(start + _PREFILL_ROWS, self.out_features)
            weight = nvfp4_decode_mlx(
                self.weight[start:end],
                self.weight_scale[start:end],
                self.weight_scale_2,
                in_features=self.in_features,
            )
            output[:, start:end] = mx.matmul(x, weight.transpose())
            mx.eval(output)
        return output

    def __call__(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"NVFP4 expected input width {self.in_features}, got {x.shape[-1]}"
            )
        output_shape = (*x.shape[:-1], self.out_features)
        if x.size == 0:
            return mx.zeros(output_shape, dtype=x.dtype)
        if x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError(f"Unsupported NVFP4 activation dtype: {x.dtype}")
        original_dtype = x.dtype
        rows = x.size // self.in_features
        main = x.reshape(rows, self.in_features).astype(mx.float32)
        if self._native_nvfp4 is not False:
            try:
                output = self._native(main)
                self._native_nvfp4 = True
            except (ValueError, TypeError):
                self._native_nvfp4 = False
                output = self._fallback(main)
        else:
            output = self._fallback(main)
        return output.reshape(output_shape).astype(original_dtype)


__all__ = ["MlxNVFP4Linear"]
