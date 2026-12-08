# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TWLA ternary linear inference on MLX Metal."""

from __future__ import annotations

import mlx.core as mx
from mlx import nn

from ...quantization.mlx_twla import (
    TWLA_GEMV_MAX_TOKENS,
    TWLA_GEMV_MAX_TOKENS_SINGLE,
    twla_gemv_mlx,
)


_TRITS_PER_WORD = 16


def _unpack_trits(words, width):
    """Decode ``[words, out]`` INT32 ternary lanes into ``[out, width]``."""
    packed = words.transpose().astype(mx.int32)
    shifts = mx.arange(_TRITS_PER_WORD, dtype=mx.int32) * 2
    codes = (packed[..., None] >> shifts) & 3
    codes = codes.reshape(packed.shape[0], -1)[:, :width]
    return codes - 1


def _quantize_activation(x, bits, clip, group_size, eps=1e-8):
    """Per-token, per-group asymmetric uniform activation quantization."""
    if bits >= 16:
        return x
    wide = x.astype(mx.float32)
    rows, columns = wide.shape
    group = columns if group_size is None or group_size <= 0 else min(group_size, columns)
    groups = (columns + group - 1) // group
    padding = groups * group - columns
    if padding:
        grouped_min = mx.pad(
            wide, [(0, 0), (0, padding)], constant_values=float("inf"),
        ).reshape(rows, groups, group).min(axis=-1)
        grouped_max = mx.pad(
            wide, [(0, 0), (0, padding)], constant_values=float("-inf"),
        ).reshape(rows, groups, group).max(axis=-1)
        work = mx.pad(wide, [(0, 0), (0, padding)])
    else:
        work = wide
        grouped_min = wide.reshape(rows, groups, group).min(axis=-1)
        grouped_max = wide.reshape(rows, groups, group).max(axis=-1)
    grouped = work.reshape(rows, groups, group)
    levels = float((1 << int(bits)) - 1)
    xmin = grouped_min * float(clip)
    xmax = grouped_max * float(clip)
    span = xmax - xmin
    scale = mx.maximum(span / levels, eps)
    zero = mx.round(-xmin / scale)
    codes = mx.clip(
        mx.round(grouped / scale[..., None] + zero[..., None]), 0.0, levels,
    )
    dequant = (codes - zero[..., None]) * scale[..., None]
    dequant = mx.where(span[..., None] <= eps, xmin[..., None], dequant)
    return dequant.reshape(rows, -1)[:, :columns].astype(x.dtype)


class MlxTWLALinear(nn.Module):
    """Decode TWLA ternary groups and multiply them on MLX Metal."""

    def __init__(
        self,
        in_features,
        out_features,
        qweight,
        scales,
        shifts,
        twla_l,
        twla_r,
        *,
        group_size,
        twla_enabled,
        act_bits,
        act_clip,
        bias=None,
    ):
        super().__init__()
        if in_features % _TRITS_PER_WORD:
            raise ValueError("TWLA input features must be divisible by 16")
        if qweight.shape != (in_features // _TRITS_PER_WORD, out_features):
            raise ValueError("TWLA qweight does not match the layer geometry")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.num_groups = (
            1 if self.group_size == -1
            else (self.in_features + self.group_size - 1) // self.group_size
        )
        if scales.shape != (self.num_groups, out_features):
            raise ValueError("TWLA scales do not match the layer geometry")
        if shifts.shape != (self.num_groups, out_features):
            raise ValueError("TWLA shifts do not match the layer geometry")
        self.qweight = mx.array(qweight).astype(mx.int32)
        self.scales = mx.array(scales).astype(mx.float32)
        self.shifts = mx.array(shifts).astype(mx.float32)
        self.twla_l = mx.array(twla_l).astype(mx.float32)
        self.twla_r = mx.array(twla_r).astype(mx.float32)
        self.twla_enabled = bool(twla_enabled)
        self.act_bits = int(act_bits)
        self.act_clip = float(act_clip)
        if bias is not None:
            if bias.shape != (out_features,):
                raise ValueError("TWLA bias does not match the output width")
            self.bias = mx.array(bias).astype(mx.float32)
        self.freeze()

    def _rotate(self, x):
        if not self.twla_enabled:
            return x
        dim_l, dim_r = self.twla_l.shape[0], self.twla_r.shape[0]
        if dim_l * dim_r != self.in_features:
            raise ValueError("TWLA rotation factors do not span the input width")
        rotated = x.reshape(x.shape[0], dim_l, dim_r)
        rotated = mx.matmul(self.twla_l, rotated)
        rotated = mx.matmul(rotated, self.twla_r)
        return rotated.reshape(x.shape[0], self.in_features)

    def _decode_group(self, group, start, end):
        width = end - start
        words = self.qweight[start // _TRITS_PER_WORD : end // _TRITS_PER_WORD]
        codes = _unpack_trits(words, width)
        return (
            codes.transpose().astype(mx.float32)
            * self.scales[group][None, :]
            + self.shifts[group][None, :]
        )

    def __call__(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"TWLA expected input width {self.in_features}, got {x.shape[-1]}"
            )
        output_shape = (*x.shape[:-1], self.out_features)
        if x.size == 0:
            return mx.zeros(output_shape, dtype=x.dtype)
        if x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError(f"Unsupported TWLA activation dtype: {x.dtype}")
        original_dtype = x.dtype
        rows = x.size // self.in_features
        flat = x.reshape(rows, self.in_features).astype(mx.float32)

        flat = self._rotate(flat)
        flat = _quantize_activation(
            flat, self.act_bits, self.act_clip, self.group_size,
        )

        gemv_limit = (
            TWLA_GEMV_MAX_TOKENS_SINGLE if self.group_size <= 0
            else TWLA_GEMV_MAX_TOKENS
        )
        if rows <= gemv_limit:
            output = twla_gemv_mlx(
                flat,
                self.qweight,
                self.scales,
                self.shifts,
                group_size=self.group_size,
                in_features=self.in_features,
                out_features=self.out_features,
                bias=self.bias if "bias" in self else None,
            )
        else:
            output = mx.zeros((rows, self.out_features), dtype=mx.float32)
            for group in range(self.num_groups):
                start = 0 if self.group_size == -1 else group * self.group_size
                end = self.in_features if self.group_size == -1 else min(
                    start + self.group_size, self.in_features,
                )
                if end <= start:
                    continue
                weight = self._decode_group(group, start, end)
                output = output + mx.matmul(flat[:, start:end], weight)
            if "bias" in self:
                output = output + self.bias
        return output.reshape(output_shape).astype(original_dtype)


__all__ = ["MlxTWLALinear"]
