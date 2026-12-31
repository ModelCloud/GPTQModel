# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch reference decode for FP8 and packed E2M1 FP4 source tensors."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .forward_dtype_lock import ForwardDtypeLockMixin, require_no_forward


_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_TABLE = (*_LEVELS, 0., *(-v for v in _LEVELS[1:]))
_E2M1_BYTE_TABLE = tuple(value for byte in range(256) for value in (_E2M1_TABLE[byte & 15], _E2M1_TABLE[byte >> 4]))
_MX_DECODE_TILE_ELEMENTS = 1 << 22
_MX_WEIGHT_TILE_ELEMENTS = 1 << 23
_MX_ROUND_TILE_ELEMENTS = 1 << 22
_MX_E8M0_OUTPUT_GROUP = 4


def decode_e2m1_rows(weight, scale, dtype, *, block_size=32):
    wide = torch.float64 if dtype == torch.float64 else torch.float32
    bits = weight.view(torch.uint8)
    out_cols = bits.shape[-1] * 2
    out = torch.empty((*bits.shape[:-1], out_cols), dtype=dtype, device=weight.device)
    if out.numel() == 0:
        return out
    rows = out.numel() // out_cols
    packed_rows = bits.reshape(rows, bits.shape[-1])
    scale_rows = scale.reshape(rows, -1)
    out_rows = out.view(rows, out_cols)
    byte_table = torch.tensor(_E2M1_BYTE_TABLE, dtype=wide, device=weight.device).view(256, 2)
    chunk_rows = max(1, _MX_DECODE_TILE_ELEMENTS // max(1, out_cols))
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        count = stop - start
        indices = packed_rows[start:stop].to(torch.int32)
        if dtype == wide:
            out_chunk = out_rows[start:stop]
            torch.index_select(byte_table, 0, indices.reshape(-1), out=out_chunk.view(-1, 2))
            del indices
            values = out_chunk.unflatten(-1, (-1, block_size))
            values.mul_(scale_rows[start:stop].to(wide)[..., None])
        else:
            values = torch.index_select(byte_table, 0, indices.reshape(-1))
            del indices
            values = values.view(count, packed_rows.shape[1], 2).flatten(-2)
            values = values.unflatten(-1, (-1, block_size))
            values.mul_(scale_rows[start:stop].to(wide)[..., None])
            out_rows[start:stop].copy_(values.flatten(-2))
            del values
    return out


def decode_weight(weight, scale, *, fp4, dtype):
    if fp4:
        return decode_e2m1_rows(weight, scale, dtype)
    if dtype == torch.float32:
        values = weight.float().unflatten(0, (-1, 32)).unflatten(-1, (-1, 32))
        values.mul_(scale.float()[:, None, :, None])
        return values.reshape(weight.shape)
    rows, cols = weight.shape
    out = torch.empty((rows, cols), dtype=dtype, device=weight.device)
    if out.numel() == 0:
        return out
    chunk_rows = max(1, _MX_WEIGHT_TILE_ELEMENTS // max(1, cols * 32)) * 32
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        chunk = weight[start:stop].float().unflatten(0, (-1, 32)).unflatten(-1, (-1, 32))
        factors = scale[start // 32 : stop // 32].float()[:, None, :, None]
        chunk.mul_(factors)
        out[start:stop].copy_(chunk.reshape(stop - start, cols))
        del chunk, factors
    return out


def decode_e8m0_e2m1(blocks, exponents, dtype):
    return decode_e2m1_rows(blocks.flatten(-2), exponents.view(torch.float8_e8m0fnu), dtype)


def decode_mxfp8_rows(weight, scale, dtype):
    """Convert E4M3 rows and their one-by-32 E8M0 factors to the requested dtype."""
    if dtype == torch.float32:
        values = weight.float().unflatten(-1, (-1, 32))
        factors = scale.view(torch.float8_e8m0fnu).float().unsqueeze(-1)
        values.mul_(factors)
        return values.flatten(-2)
    out = torch.empty(weight.shape, dtype=dtype, device=weight.device)
    if out.numel() == 0:
        return out
    cols = weight.shape[-1]
    rows = weight.numel() // cols
    weight_rows = weight.reshape(rows, cols)
    scale_rows = scale.reshape(rows, -1)
    out_rows = out.view(rows, cols)
    chunk_rows = max(1, _MX_DECODE_TILE_ELEMENTS // max(1, cols))
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        chunk = weight_rows[start:stop].float().unflatten(-1, (-1, 32))
        factors = scale_rows[start:stop].view(torch.float8_e8m0fnu).float().unsqueeze(-1)
        chunk.mul_(factors)
        out_rows[start:stop].copy_(chunk.flatten(-2))
        del chunk, factors
    return out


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
        blocks = self.blocks.split(rows)
        biases = (None,) * len(blocks) if self.bias is None else self.bias.to(self.accumulation_dtype).split(rows)
        if len(blocks) == 1:
            with torch.autocast(x.device.type, enabled=False):
                weight = decode_e8m0_e2m1(blocks[0], self.scales, self.accumulation_dtype)
                return F.linear(wide, weight, biases[0]).to(x.dtype)
        out = torch.empty((*x.shape[:-1], self.out_features), dtype=x.dtype, device=x.device)
        pending = []
        pending_start = 0
        with torch.autocast(x.device.type, enabled=False):
            start = 0
            for part, scales, bias in zip(blocks, self.scales.split(rows), biases, strict=True):
                weight = decode_e8m0_e2m1(part, scales, self.accumulation_dtype)
                stop = start + part.shape[0]
                pending.append(F.linear(wide, weight, bias).to(x.dtype))
                del weight
                if len(pending) >= _MX_E8M0_OUTPUT_GROUP or stop == self.out_features:
                    if torch.is_grad_enabled():
                        combined = pending[0] if len(pending) == 1 else torch.cat(pending, dim=-1)
                        out[..., pending_start:stop].copy_(combined)
                        del combined
                    else:
                        torch.cat(pending, dim=-1, out=out[..., pending_start:stop])
                    pending.clear()
                    pending_start = stop
                start = stop
        return out


def nearest_e2m1(x: torch.Tensor) -> torch.Tensor:
    """E2M1 rounding to nearest, ties to even, with finite saturation."""
    out_dtype = torch.promote_types(x.dtype, torch.float32)
    out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
    if out.numel() == 0:
        return out
    if x.ndim == 0:
        magnitude = x.abs()
        magnitude.clamp_(max=6.0)
        result = torch.zeros_like(magnitude, dtype=out_dtype)
        for boundary, code_value, ties_up in (
            (0.25, 0.5, False), (0.75, 1.0, True), (1.25, 1.5, False),
            (1.75, 2.0, True), (2.5, 3.0, False), (3.5, 4.0, True), (5.0, 6.0, False),
        ):
            mask = magnitude >= boundary if ties_up else magnitude > boundary
            result.masked_fill_(mask, code_value)
            del mask
        return result.copysign_(x)
    row_elements = x.numel() // x.shape[0]
    chunk_rows = max(1, _MX_ROUND_TILE_ELEMENTS // max(1, row_elements))
    for start in range(0, x.shape[0], chunk_rows):
        stop = min(x.shape[0], start + chunk_rows)
        part = x[start:stop]
        magnitude = part.abs()
        magnitude.clamp_(max=6.0)
        result = out[start:stop]
        result.zero_()
        for boundary, code_value, ties_up in (
            (0.25, 0.5, False), (0.75, 1.0, True), (1.25, 1.5, False),
            (1.75, 2.0, True), (2.5, 3.0, False), (3.5, 4.0, True), (5.0, 6.0, False),
        ):
            mask = magnitude >= boundary if ties_up else magnitude > boundary
            result.masked_fill_(mask, code_value)
            del mask
        result.copysign_(part)
        del magnitude
    return out
