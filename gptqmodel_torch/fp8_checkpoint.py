# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Read scaled E4M3FN weights as bounded BF16 tiles for checkpoint conversion."""

from dataclasses import dataclass

import torch

from .checkpoint import CheckpointIndexView


def block_fp8_shape(metadata):
    block = metadata.get("weight_block_size")
    if (
        metadata.get("fmt") not in ("e4m3", "float8_e4m3fn") or metadata.get("activation_scheme") != "dynamic"
        or not isinstance(block, (list, tuple)) or len(block) != 2
        or any(type(size) is not int or size <= 0 for size in block)
    ):
        raise ValueError("Expected a dynamic block-scaled E4M3FN source checkpoint")
    return tuple(block)


def validate_channel_fp8_config(metadata):
    groups = metadata.get("config_groups")
    group = next(iter(groups.values())) if isinstance(groups, dict) and len(groups) == 1 else None
    weights = group.get("weights") if isinstance(group, dict) else None
    if (
        metadata.get("format") != "float-quantized"
        or metadata.get("quantization_status") != "compressed"
        or not isinstance(weights, dict)
        or group.get("targets") != ["Linear"]
        or group.get("format") != "float-quantized"
        or weights.get("strategy") != "channel"
        or weights.get("type") != "float"
        or weights.get("num_bits") != 8
        or weights.get("dynamic") is not False
        or weights.get("symmetric") is not True
    ):
        raise ValueError("Expected a compressed per-channel E4M3FN weight checkpoint")


@dataclass(frozen=True)
class _FP8Weight:
    name: str
    weight: object
    scale: object
    block: tuple[int, int]
    row_segment: int | None = None
    row_order: tuple[tuple[int, int, int], ...] = ()

    @property
    def dtype(self):
        return torch.bfloat16

    @property
    def shape(self):
        return self.weight.shape

    @property
    def wire(self):
        return self.weight.wire

    def load(self, *, rows=None):
        total, width = self.shape
        start, stop = (0, total) if rows is None else rows
        if not self.row_order:
            return self._load_physical_rows(start, stop)
        result = torch.empty((stop - start, width), dtype=self.dtype)
        for target, source, length in self.row_order:
            lo, hi = max(start, target), min(stop, target + length)
            if lo < hi:
                result[lo - start : hi - start].copy_(self._load_physical_rows(source + lo - target, source + hi - target))
        return result

    def _load_physical_rows(self, start, stop):
        width = self.shape[1]
        row_block, col_block = self.block
        rows = torch.arange(start, stop)
        if self.row_segment is None:
            blocks = rows // row_block
        else:
            per_segment = (self.row_segment + row_block - 1) // row_block
            blocks = (rows // self.row_segment) * per_segment + (rows % self.row_segment) // row_block
        first, last = blocks[0].item(), blocks[-1].item() + 1
        scales = self.scale.load(rows=(first, last))
        if not torch.isfinite(scales).all() or (scales < 0).any():
            raise ValueError(f"{self.name}: expected finite nonnegative FP8 dequantization scales")
        values = self.weight.load(rows=(start, stop)).float().reshape(stop - start, width // col_block, col_block)
        return values.mul_(scales.index_select(0, blocks - first).unsqueeze(-1)).flatten(1).to(self.dtype)


def dequantize_block_fp8_index(index, projections, block, *, row_segments=None, row_orders=None):
    """Pair each FP8 weight with its per-block scale without materializing the checkpoint."""
    return _dequantize_fp8_index(
        index, projections, block, "_scale_inv", torch.float32, row_segments=row_segments, row_orders=row_orders,
    )


def dequantize_channel_fp8_index(index, projections):
    """Pair each E4M3FN projection with its BF16 output-channel scales."""
    return _dequantize_fp8_index(index, projections, None, "_scale", torch.bfloat16)


def _dequantize_fp8_index(index, projections, block, suffix, scale_dtype, *, row_segments=None, row_orders=None):
    refs = dict(index.refs)
    for name in sorted(projections):
        weight = refs.get(name)
        if weight is None or weight.dtype != torch.float8_e4m3fn:
            if block is None:
                raise ValueError(f"{name}: expected a per-channel E4M3FN projection")
            continue
        scale = refs.pop(name + suffix, None)
        if len(weight.shape) != 2:
            raise ValueError(f"{name}: expected a matrix of E4M3FN weights")
        rows, width = weight.shape
        row_block, col_block = block or (1, width)
        if scale is None or width % col_block or scale.dtype != scale_dtype:
            raise ValueError(f"{name}: missing or invalid FP8 dequantization scales")
        order = (row_orders or {}).get(name, ())
        segment = None
        if order or scale.shape != ((rows + row_block - 1) // row_block, width // col_block):
            segment = (row_segments or {}).get(name)
            if not segment or rows % segment or scale.shape != (
                (rows // segment) * ((segment + row_block - 1) // row_block), width // col_block,
            ):
                raise ValueError(f"{name}: missing or invalid FP8 dequantization scales")
        refs[name] = _FP8Weight(name, weight, scale, (row_block, col_block), segment, order)
    return CheckpointIndexView(refs)
