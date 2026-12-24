# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Read scaled E4M3FN weights as bounded BF16 tiles for checkpoint conversion."""

from dataclasses import dataclass

import torch

from .checkpoint import CheckpointIndexView


def block_fp8_shape(metadata):
    block = metadata.get("weight_block_size")
    if (
        metadata.get("fmt") not in ("e4m3", "float8_e4m3fn")
        or metadata.get("activation_scheme") != "dynamic"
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


def validate_static_tensor_fp8_config(metadata):
    ignored = metadata.get("ignored_layers")
    if (
        metadata.get("activation_scheme") != "static" or metadata.get("kv_cache_scheme") != "static"
        or not isinstance(ignored, list) or len(ignored) != 2
        or "lm_head" not in ignored or "model.embed_tokens" not in ignored
        or metadata.get("weight_block_size") is not None
    ):
        raise ValueError("Expected the Hy3 static per-tensor E4M3FN checkpoint format")


@dataclass(frozen=True)
class _FP8Weight:
    name: str
    weight: object
    scale: object
    block: tuple[int, int] | None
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
        if self.block is None:
            scale = self._read_scale()
            return self.weight.load(rows=(start, stop)).float().mul_(scale).to(self.dtype)
        width = self.shape[1]
        row_block, col_block = self.block
        rows = torch.arange(start, stop)
        if self.row_segment is None:
            blocks = rows // row_block
        else:
            per_segment = (self.row_segment + row_block - 1) // row_block
            blocks = (rows // self.row_segment) * per_segment + (rows % self.row_segment) // row_block
        first, last = blocks[0].item(), blocks[-1].item() + 1
        scales = self._read_scale(rows=(first, last))
        values = self.weight.load(rows=(start, stop)).float().reshape(stop - start, width // col_block, col_block)
        return values.mul_(scales.index_select(0, blocks - first).unsqueeze(-1)).flatten(1).to(self.dtype)

    def _read_scale(self, **kwargs):
        scale = self.scale.load(**kwargs)
        if scale.dtype == torch.uint8:
            scale = scale.view(torch.float8_e8m0fnu).float()
        if not torch.isfinite(scale).all() or (scale < 0).any():
            raise ValueError(f"{self.name}: expected finite nonnegative FP8 dequantization scales")
        return scale


def dequantize_block_fp8_index(index, projections, block, *, row_segments=None, row_orders=None):
    """Pair each FP8 weight with its per-block scale without materializing the checkpoint."""
    return _dequantize_fp8_index(
        index, projections, block, "_scale_inv", torch.float32, row_segments=row_segments, row_orders=row_orders,
    )


def dequantize_mxfp8_index(index, projections, *, suffix="_scale_inv"):
    """Pair E4M3FN matrices with serialized E8M0 scales for one-by-32 weight blocks."""
    for name in sorted(projections):
        ref = index.refs.get(name)
        if ref is None or ref.dtype != torch.float8_e4m3fn:
            raise ValueError(f"{name}: expected an MXFP8 matrix")
    return _dequantize_fp8_index(index, projections, (1, 32), suffix, torch.uint8)


def dequantize_qscale_fp8_index(index, projections, block):
    """Pair FP8 projections with Mistral's sibling ``qscale_weight`` block scales."""
    return _dequantize_fp8_index(
        index,
        projections,
        block,
        "",
        torch.float32,
        scale_key=lambda name: name.removesuffix(".weight") + ".qscale_weight",
    )


def dequantize_channel_fp8_index(index, projections):
    """Pair each E4M3FN projection with its BF16 output-channel scales."""
    return _dequantize_fp8_index(index, projections, None, "_scale", torch.bfloat16)


def dequantize_static_tensor_fp8_index(index, projections):
    """Read Hy3's BF16 scalar weight scales and consume its FP8 input calibration keys."""
    refs = dict(index.refs)
    for name in sorted(projections):
        weight = refs.get(name)
        if weight is None or weight.dtype != torch.float8_e4m3fn or len(weight.shape) != 2:
            raise ValueError(f"{name}: expected a per-tensor E4M3FN projection")
        scale = refs.pop(f"{name}_scale", None)
        activation = refs.pop(f"{name.removesuffix('.weight')}.input_scale", None)
        if scale is None or scale.shape != () or scale.dtype != torch.bfloat16:
            raise ValueError(f"{name}: expected a BF16 scalar FP8 weight scale")
        if activation is None or activation.shape != (1,) or activation.dtype != torch.float32:
            raise ValueError(f"{name}: expected a single FP32 FP8 input scale")
        refs[name] = _FP8Weight(name, weight, scale, None)
    return CheckpointIndexView(refs)


def _dequantize_fp8_index(
    index,
    projections,
    block,
    suffix,
    scale_dtype,
    *,
    row_segments=None,
    row_orders=None,
    scale_key=None,
):
    refs = dict(index.refs)
    for name in sorted(projections):
        weight = refs.get(name)
        if weight is None or weight.dtype != torch.float8_e4m3fn:
            if block is None:
                raise ValueError(f"{name}: expected a per-channel E4M3FN projection")
            continue
        scale_name = scale_key(name) if scale_key is not None else name + suffix
        scale = refs.pop(scale_name, None)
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
