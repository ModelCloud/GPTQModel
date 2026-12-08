# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LLVQ packed linear inference on MLX Metal."""

from __future__ import annotations

import mlx.core as mx
from mlx import nn

from ...quantization.mlx_llvq import (
    gemv_applies,
    llvq_decode_mlx,
    llvq_gemv_mlx,
    llvq_rotate_mlx,
)


# Each tile costs one forced evaluation, so wide layers want wide tiles: a
# 4096-column MLP layer drops from 7.6 ms to 3.3 ms at 128 tokens when the
# tile grows from 512 to 2048 rows. A 2048-row tile holds at most 33 MB.
_PREFILL_ROWS = 2048
# A decoded weight at or below this size (72 Mi values, 288 MB FP32) is cheaper
# to rebuild in one call than through the tiled loop, which evaluates every
# output tile. The cap covers the 56-65 Mi MLP layers of 7-8B models.
_FULL_DECODE_VALUES = 72 * 1024 * 1024


class MlxLLVQLinear(nn.Module):
    """Decode LLVQ shell indices inside Metal and multiply packed weights."""

    def __init__(
        self,
        in_features,
        out_features,
        codes,
        row_scales,
        gain_centroids,
        rotation_signs,
        rotation_small,
        tail=None,
        bias=None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("LLVQ needs positive input and output features")
        if codes.ndim != 3 or codes.shape[2] != 6:
            raise ValueError("LLVQ shell codes must have shape [out, blocks, 6]")
        if codes.shape[1] * 24 > in_features:
            raise ValueError("LLVQ shell codes exceed the input width")
        if codes.shape[0] != out_features or row_scales.shape != (out_features,):
            raise ValueError("LLVQ row metadata does not match the layer")
        if rotation_signs.shape != (in_features,):
            raise ValueError("LLVQ rotation signs do not match the input width")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.nblocks = int(codes.shape[1])
        self.tail_len = self.in_features - self.nblocks * 24
        self.rotation_m = self.in_features & -self.in_features
        self.rotation_k = self.in_features // self.rotation_m

        self.codes = mx.array(codes).astype(mx.uint8)
        self.row_scales = mx.array(row_scales).astype(mx.float32)
        self.gain_centroids = mx.array(gain_centroids).astype(mx.float32)
        self.rotation_signs = mx.array(rotation_signs).astype(mx.float32)
        self.rotation_small = mx.array(rotation_small).astype(mx.float32)
        if self.tail_len:
            if tail is None or tail.shape != (out_features, self.tail_len):
                raise ValueError("LLVQ tail does not match the layer geometry")
            self.tail = mx.array(tail).astype(mx.float32)
        if bias is not None:
            if bias.shape != (out_features,):
                raise ValueError("LLVQ bias does not match the output width")
            self.bias = mx.array(bias).astype(mx.float32)
        self.freeze()

    def _rotate(self, x):
        rows = x.shape[0]
        rotated = llvq_rotate_mlx(
            x, self.rotation_signs,
            width=self.rotation_m, blocks=self.rotation_k,
        )
        if self.rotation_k > 1:
            shaped = rotated.reshape(rows, self.rotation_k, self.rotation_m)
            # MLX's matmul uses reduced-precision matrix units on Apple
            # silicon. The odd factor is tiny (k <= 255), so an explicit FP32
            # contraction keeps the rotation bit-comparable to Torch.
            shaped = (
                shaped.transpose(0, 2, 1)[..., None, :]
                * self.rotation_small[None, None, :, :]
            ).sum(axis=-1)
            rotated = shaped.transpose(0, 2, 1).reshape(rows, self.in_features)
        return rotated

    def _prefill(self, x):
        if self.in_features * self.out_features <= _FULL_DECODE_VALUES:
            weight = llvq_decode_mlx(
                self.codes, self.row_scales, self.gain_centroids,
            )
            return mx.matmul(x, weight.transpose())
        output = mx.zeros((x.shape[0], self.out_features), dtype=mx.float32)
        for start in range(0, self.out_features, _PREFILL_ROWS):
            end = min(start + _PREFILL_ROWS, self.out_features)
            weight = llvq_decode_mlx(
                self.codes[start:end],
                self.row_scales[start:end],
                self.gain_centroids,
            )
            output[:, start:end] = mx.matmul(x, weight.transpose())
            mx.eval(output)
        return output

    def __call__(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"LLVQ expected input width {self.in_features}, got {x.shape[-1]}"
            )
        output_shape = (*x.shape[:-1], self.out_features)
        if x.size == 0:
            return mx.zeros(output_shape, dtype=x.dtype)
        if x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError(f"Unsupported LLVQ activation dtype: {x.dtype}")

        original_dtype = x.dtype
        rows = x.size // self.in_features
        rotated = self._rotate(x.reshape(rows, self.in_features).astype(mx.float32))
        used_gemv = bool(self.nblocks) and gemv_applies(
            rows, self.in_features, self.out_features,
        )
        if self.nblocks:
            main = rotated[:, : self.nblocks * 24]
            if used_gemv:
                output = llvq_gemv_mlx(
                    main,
                    self.codes,
                    self.row_scales,
                    self.gain_centroids,
                    self.bias if "bias" in self else None,
                )
            else:
                output = self._prefill(main)
        else:
            output = mx.zeros((rows, self.out_features), dtype=mx.float32)
        if self.tail_len:
            # The tail is narrow (fewer than 24 columns); keep its FP32
            # contraction exact instead of paying MLX's matrix-unit rounding.
            output = output + (
                rotated[:, self.nblocks * 24 :][:, None, :] * self.tail[None, :, :]
            ).sum(axis=-1)
        if "bias" in self and not used_gemv:
            output = output + self.bias
        return output.reshape(output_shape).astype(original_dtype)


__all__ = ["MlxLLVQLinear"]
