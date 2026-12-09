# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SINQ packed linear inference on MLX Metal."""

from __future__ import annotations

import mlx.core as mx
from mlx import nn


class MlxSINQLinear(nn.Module):
    """Apply SINQ's input-column scale around an MLX affine GPTQ matmul."""

    def __init__(self, linear, scale):
        super().__init__()
        self.linear = linear
        self.scale = mx.array(scale).astype(mx.float32)
        self.freeze()

    def __call__(self, x):
        if x.shape[-1] != self.scale.shape[0]:
            raise ValueError(
                f"SINQ expected input width {self.scale.shape[0]}, got {x.shape[-1]}"
            )
        output_shape = (*x.shape[:-1], self.linear.weight.shape[0])
        if x.size == 0:
            return mx.zeros(output_shape, dtype=x.dtype)
        original_dtype = x.dtype
        rows = x.size // self.scale.shape[0]
        scaled = x.reshape(rows, self.scale.shape[0]).astype(mx.float32) * self.scale
        output = self.linear(scaled)
        return output.reshape(output_shape).astype(original_dtype)


__all__ = ["MlxSINQLinear"]
