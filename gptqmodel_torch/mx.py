# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch reference decode for FP8 and packed E2M1 FP4 source tensors."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .forward_dtype_lock import ForwardDtypeLockMixin, require_no_forward


_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_e2m1_rows(weight, scale, dtype, *, block_size=32):
    wide = torch.float64 if dtype == torch.float64 else torch.float32
    bits = weight.view(torch.uint8)
    codes = torch.stack((bits & 15, bits >> 4), dim=-1).flatten(-2)
    table = torch.tensor((*_LEVELS, 0., *(-v for v in _LEVELS[1:])), dtype=wide, device=weight.device)
    values = table[codes.long()].unflatten(-1, (-1, block_size))
    return (values * scale.to(wide)[..., None]).flatten(-2).to(dtype)


def decode_weight(weight, scale, *, fp4, dtype):
    if fp4:
        return decode_e2m1_rows(weight, scale, dtype)
    values = weight.float().unflatten(0, (-1, 32)).unflatten(-1, (-1, 32))
    return (values * scale.float()[:, None, :, None]).reshape(weight.shape).to(dtype)


def decode_e8m0_e2m1(blocks, exponents, dtype):
    return decode_e2m1_rows(blocks.flatten(-2), exponents.view(torch.float8_e8m0fnu), dtype)


def decode_mxfp8_rows(weight, scale, dtype):
    """Convert E4M3 rows and their one-by-32 E8M0 factors to the requested dtype."""
    factors = scale.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
    return (weight.float().unflatten(-1, (-1, 32)) * factors).flatten(-2).to(dtype)


@dataclass(frozen=True)
class MxFp4Weight:
    """Read a dense row tile from a packed matrix and its E8M0 scales."""

    name: str
    blocks: object
    exponents: object
    dtype = torch.bfloat16

    @property
    def shape(self):
        rows, blocks = self.exponents.shape
        return rows, blocks * 32

    @property
    def row_bytes(self):
        return self.shape[1] * self.dtype.itemsize

    def load(self, *, rows=None):
        scales = self.exponents.load(rows=rows)
        blocks = self.blocks.load(rows=rows).reshape(*scales.shape, 16)
        return decode_e8m0_e2m1(blocks, scales, self.dtype)


class E8M0Linear(ForwardDtypeLockMixin, nn.Module):
    """A block-32 native MXFP4 linear with bounded, operation-local decode."""

    def __init__(self, in_features, out_features, *, bias=True):
        super().__init__()
        if in_features % 32:
            raise ValueError("MXFP4 projection inputs must align with its 32-element blocks")
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("blocks", torch.empty(out_features, in_features // 32, 16, dtype=torch.uint8))
        self.register_buffer("scales", torch.empty(out_features, in_features // 32, dtype=torch.uint8))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.accumulation_dtype = torch.float32

    def set_scales(self, scales, *, device):
        require_no_forward(self, "set MXFP4 scales")
        maximum = scales.amax().item()
        if maximum == 255:
            raise ValueError("MXFP4 scales cannot use the E8M0 NaN code")
        self.accumulation_dtype = torch.float64 if maximum >= 253 else torch.float32
        self.scales = scales.to(device)

    def forward(self, x):
        rows = max(1, 2**19 // self.in_features)
        wide = x.to(self.accumulation_dtype)
        parts = []
        blocks = self.blocks.split(rows)
        biases = (None,) * len(blocks) if self.bias is None else self.bias.to(self.accumulation_dtype).split(rows)
        with torch.autocast(x.device.type, enabled=False):
            for part, scales, bias in zip(blocks, self.scales.split(rows), biases, strict=True):
                weight = decode_e8m0_e2m1(part, scales, self.accumulation_dtype)
                parts.append(F.linear(wide, weight, bias).to(x.dtype))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


def nearest_e2m1(x: torch.Tensor) -> torch.Tensor:
    """E2M1 rounding to nearest, ties to even, with finite saturation."""
    magnitude = x.abs().clamp(max=6.0)
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    for boundary, code_value, ties_up in (
        (0.25, 1, False), (0.75, 2, True), (1.25, 3, False),
        (1.75, 4, True), (2.5, 5, False), (3.5, 6, True), (5.0, 7, False),
    ):
        code = torch.where(magnitude >= boundary if ties_up else magnitude > boundary, code_value, code)
    values = torch.tensor(_LEVELS, device=x.device)
    return values[code.long()].copysign(x)
