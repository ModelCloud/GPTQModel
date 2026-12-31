# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MixLLM output-channel mixed-precision Torch quantizer (clean-room).

Rows selected by the global salience pass are stored at 8-bit symmetric
precision; all remaining rows use 4-bit asymmetric group quantization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from .config import MixLLMConfig
from .mixllm_codec import HIGH_BITS, LAYOUT_ID, LOW_BITS, group_count


_CLIP_RATIOS: Tuple[float, ...] = tuple(step / 100.0 for step in range(80, 101, 2))
_FP16_MIN = 2.0 ** -24
_FP16_MAX = 65504.0
_ROW_CHUNK_ELEMENTS = 4 << 20


@dataclass
class MixLLMQuantResult:
    """Packed payload produced by :class:`MixLLM`."""

    w4_codes: torch.Tensor
    w4_scales: torch.Tensor
    w4_zeros: torch.Tensor
    w8_codes: torch.Tensor
    w8_scales: torch.Tensor
    low_indices: torch.Tensor
    high_indices: torch.Tensor
    quantized_weight: Optional[torch.Tensor]
    in_features: int
    out_features: int
    group_size: int
    low_bits: int = LOW_BITS
    high_bits: int = HIGH_BITS
    layout_version: str = LAYOUT_ID
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def low_rows(self) -> int:
        return int(self.low_indices.numel())

    @property
    def high_rows(self) -> int:
        return int(self.high_indices.numel())


def _finite_positive_scale(scale: torch.Tensor) -> torch.Tensor:
    stored = scale.to(torch.float16)
    if not bool(torch.isfinite(stored).all()) or not bool((stored > 0).all()):
        raise ValueError(
            "MixLLM cannot store a finite positive FP16 scale for this weight group."
        )
    return stored


def _w4_grid(lo: torch.Tensor, hi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Choose a 4-bit affine grid covering one-sided or mixed-sign groups.

    One-sided groups pin the zero point at the boundary code (0 for
    non-negative weights, 15 for non-positive weights) so distinct weights do
    not collapse onto one code.
    """

    nonneg = lo >= 0
    nonpos = hi <= 0
    mixed = ~(nonneg | nonpos)
    span = (hi - lo).clamp_min(1e-5)
    scale_mixed = span / 15.0
    scale_nonneg = hi.clamp_min(1e-5) / 15.0
    scale_nonpos = (-lo).clamp_min(1e-5) / 15.0
    scale_f32 = torch.where(mixed, scale_mixed, torch.where(nonneg, scale_nonneg, scale_nonpos))
    scale = _finite_positive_scale(scale_f32)
    stored_scale = scale.to(torch.float64)
    zero = torch.where(
        mixed,
        (-(lo / stored_scale).round()).clamp(0.0, 15.0),
        torch.where(nonneg, torch.zeros_like(lo), torch.full_like(lo, 15.0)),
    )
    return scale, zero


def quantize_w4_rows(
    weight: torch.Tensor,
    *,
    group_size: int = 128,
    clip_ratios: Sequence[float] = _CLIP_RATIOS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return codes, stored FP16 scales, uint8 zeros, and decoded FP64 rows.

    Rows are processed in bounded chunks; codes are computed against the stored
    FP16 scale and uint8 zero point so the packed payload decodes exactly.
    """

    if weight.ndim != 2 or weight.shape[1] == 0:
        raise ValueError("MixLLM W4 quantization requires a non-empty [rows, K] tensor.")
    rows, columns = weight.shape
    groups = group_count(columns, group_size)
    if rows == 0:
        return (
            torch.empty((0, columns), dtype=torch.uint8, device=weight.device),
            torch.empty((0, groups), dtype=torch.float16, device=weight.device),
            torch.empty((0, groups), dtype=torch.uint8, device=weight.device),
            torch.empty((0, columns), dtype=torch.float64, device=weight.device),
        )
    chunk_rows = max(1, _ROW_CHUNK_ELEMENTS // (groups * group_size))
    codes, scales, zeros, decoded = [], [], [], []
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        c, s, z, d = _quantize_w4_chunk(
            weight[start:stop], group_size=group_size, clip_ratios=clip_ratios
        )
        codes.append(c)
        scales.append(s)
        zeros.append(z)
        decoded.append(d)
    return (
        torch.cat(codes, dim=0),
        torch.cat(scales, dim=0),
        torch.cat(zeros, dim=0),
        torch.cat(decoded, dim=0),
    )


def _quantize_w4_chunk(
    weight: torch.Tensor,
    *,
    group_size: int,
    clip_ratios: Sequence[float],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, columns = weight.shape
    groups = group_count(columns, group_size)
    grouped = weight.view(rows, groups, group_size)
    min_val = grouped.amin(dim=-1)
    max_val = grouped.amax(dim=-1)
    best_mse = torch.full((rows, groups), float("inf"), dtype=torch.float64, device=weight.device)
    best_ratio = torch.full((rows, groups), 1.0, dtype=torch.float64, device=weight.device)
    best_scale = None
    best_zero = None
    for ratio in clip_ratios:
        lo = min_val * ratio
        hi = max_val * ratio
        scale, zero = _w4_grid(lo, hi)
        codes = ((grouped / scale.to(torch.float64).unsqueeze(-1)).round() + zero.unsqueeze(-1)).clamp(0.0, 15.0)
        decoded = (codes - zero.unsqueeze(-1)) * scale.to(torch.float64).unsqueeze(-1)
        mse = (decoded - grouped).square().mean(dim=-1)
        better = mse < best_mse
        if best_scale is None:
            best_scale = scale.clone()
            best_zero = zero.clone()
        best_scale = torch.where(better, scale, best_scale)
        best_zero = torch.where(better, zero, best_zero)
        best_mse = torch.where(better, mse, best_mse)
        best_ratio = torch.where(better, torch.full_like(best_ratio, ratio), best_ratio)
    # Fallback to unclipped (ratio=1) if it beats the clipped selection.
    scale_base, zero_base = _w4_grid(min_val, max_val)
    codes_base = ((grouped / scale_base.to(torch.float64).unsqueeze(-1)).round() + zero_base.unsqueeze(-1)).clamp(0.0, 15.0)
    decoded_base = (codes_base - zero_base.unsqueeze(-1)) * scale_base.to(torch.float64).unsqueeze(-1)
    mse_base = (decoded_base - grouped).square().mean(dim=-1)
    use_base = mse_base <= best_mse
    scale = torch.where(use_base, scale_base, best_scale)
    zero = torch.where(use_base, zero_base, best_zero)
    codes = ((grouped / scale.to(torch.float64).unsqueeze(-1)).round() + zero.unsqueeze(-1)).clamp(0.0, 15.0).to(torch.uint8)
    decoded = (codes.to(torch.float64) - zero.unsqueeze(-1)) * scale.to(torch.float64).unsqueeze(-1)
    return (
        codes.view(rows, columns),
        scale,
        zero.to(torch.uint8),
        decoded.view(rows, columns),
    )


def quantize_w8_rows(
    weight: torch.Tensor,
    *,
    group_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return int8 codes, stored FP16 scales, and decoded FP64 rows."""

    if weight.ndim != 2 or weight.shape[1] == 0:
        raise ValueError("MixLLM W8 quantization requires a non-empty [rows, K] tensor.")
    rows, columns = weight.shape
    groups = group_count(columns, group_size)
    if rows == 0:
        return (
            torch.empty((0, columns), dtype=torch.int8, device=weight.device),
            torch.empty((0, groups), dtype=torch.float16, device=weight.device),
            torch.empty((0, columns), dtype=torch.float64, device=weight.device),
        )
    chunk_rows = max(1, _ROW_CHUNK_ELEMENTS // (groups * group_size))
    codes, scales, decoded = [], [], []
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        c, s, d = _quantize_w8_chunk(weight[start:stop], group_size=group_size)
        codes.append(c)
        scales.append(s)
        decoded.append(d)
    return (
        torch.cat(codes, dim=0),
        torch.cat(scales, dim=0),
        torch.cat(decoded, dim=0),
    )


def _quantize_w8_chunk(
    weight: torch.Tensor,
    *,
    group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, columns = weight.shape
    groups = group_count(columns, group_size)
    grouped = weight.view(rows, groups, group_size)
    scale = _finite_positive_scale(grouped.abs().amax(dim=-1).clamp_min(1e-5) / 127.0)
    codes = (grouped / scale.to(torch.float64).unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8)
    decoded = codes.to(torch.float64) * scale.to(torch.float64).reshape(rows, groups, 1)
    return codes.view(rows, columns), scale, decoded.view(rows, columns)


def low_bit_delta(
    weight: torch.Tensor,
    *,
    bits: int = LOW_BITS,
    group_size: int = 128,
) -> torch.Tensor:
    """Return ``decode(quantize(weight)) - weight`` in FP64 for salience scoring."""

    if bits != LOW_BITS:
        raise ValueError(f"MixLLM low_bit_delta requires {LOW_BITS}-bit rows, got {bits}.")
    rows, columns = weight.shape
    grouped = weight.to(torch.float64).view(rows, group_count(columns, group_size), group_size)
    min_val = grouped.amin(dim=-1)
    max_val = grouped.amax(dim=-1)
    scale, zero = _w4_grid(min_val, max_val)
    codes = ((grouped / scale.to(torch.float64).unsqueeze(-1)).round() + zero.unsqueeze(-1)).clamp(0.0, 15.0)
    decoded = (codes - zero.unsqueeze(-1)) * scale.to(torch.float64).unsqueeze(-1)
    return (decoded - grouped).view(rows, columns)


class MixLLM:
    """Per-module MixLLM mixed-precision weight quantizer."""

    def __init__(
        self,
        module,
        qcfg: MixLLMConfig,
        *,
        high_rows: Optional[Sequence[int]] = None,
        region_timer=None,
    ):
        del region_timer
        self.qcfg = qcfg
        self.module = getattr(module, "module", module)
        self.module_name = getattr(module, "full_name", getattr(module, "name", ""))
        weight = getattr(self.module, "weight", None)
        if type(self.module).__name__ == "Conv1D":
            raise ValueError(f"MixLLM does not support Conv1D projections (`{self.module_name}`).")
        if not torch.is_tensor(weight) or weight.ndim != 2:
            raise ValueError(f"MixLLM requires a 2-D weight at `{self.module_name}`.")
        self.weight = weight.detach()
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])
        self.group_size = int(qcfg.group_size)
        self.bits = int(qcfg.bits)
        self.high_bits = int(qcfg.high_bits)
        group_count(self.in_features, self.group_size)
        if high_rows is None:
            high_rows = ()
        self.high_rows = sorted({int(row) for row in high_rows})
        if any(row < 0 or row >= self.out_features for row in self.high_rows):
            raise ValueError("MixLLM high_rows indices must lie in [0, out_features).")
        self.fallback = None
        self.expected_nsamples = None
        self.fwd_counter = 0

    def free(self) -> None:
        self.weight = None

    def add_batch(self, inp, out=None, *args, **kwargs) -> None:
        del inp, out, args, kwargs
        self.fwd_counter += 1

    @torch.inference_mode()
    def quantize(self):
        if self.weight is None:
            raise RuntimeError("MixLLM task was already freed.")
        weight = self.weight.to(torch.float64)
        if not bool(torch.isfinite(weight).all()):
            raise ValueError(f"MixLLM requires finite weights at `{self.module_name}`.")
        high_set = set(self.high_rows)
        low_set = [row for row in range(self.out_features) if row not in high_set]
        low_indices = torch.tensor(low_set, dtype=torch.int32, device=weight.device)
        high_indices = torch.tensor(self.high_rows, dtype=torch.int32, device=weight.device)
        if low_indices.numel():
            ratios = _CLIP_RATIOS if bool(getattr(self.qcfg, "use_clip", True)) else (1.0,)
            low_codes, low_scales, low_zeros, low_decoded = quantize_w4_rows(
                weight.index_select(0, low_indices.to(torch.long)),
                group_size=self.group_size,
                clip_ratios=ratios,
            )
        else:
            groups = group_count(self.in_features, self.group_size)
            low_codes = torch.empty((0, self.in_features), dtype=torch.uint8, device=weight.device)
            low_scales = torch.empty((0, groups), dtype=torch.float16, device=weight.device)
            low_zeros = torch.empty((0, groups), dtype=torch.uint8, device=weight.device)
            low_decoded = torch.empty((0, self.in_features), dtype=torch.float64, device=weight.device)
        if high_indices.numel():
            high_codes, high_scales, high_decoded = quantize_w8_rows(
                weight.index_select(0, high_indices.to(torch.long)),
                group_size=self.group_size,
            )
        else:
            groups = group_count(self.in_features, self.group_size)
            high_codes = torch.empty((0, self.in_features), dtype=torch.int8, device=weight.device)
            high_scales = torch.empty((0, groups), dtype=torch.float16, device=weight.device)
            high_decoded = torch.empty((0, self.in_features), dtype=torch.float64, device=weight.device)
        decoded = torch.empty_like(weight)
        if low_indices.numel():
            decoded.index_copy_(0, low_indices.to(torch.long), low_decoded)
        if high_indices.numel():
            decoded.index_copy_(0, high_indices.to(torch.long), high_decoded)
        quantized = decoded.to(dtype=self.weight.dtype)
        if not bool(torch.isfinite(quantized).all()):
            raise ValueError(f"MixLLM replay weight at `{self.module_name}` exceeds {self.weight.dtype} range.")
        result = MixLLMQuantResult(
            w4_codes=low_codes.cpu(),
            w4_scales=low_scales.cpu(),
            w4_zeros=low_zeros.cpu(),
            w8_codes=high_codes.cpu(),
            w8_scales=high_scales.cpu(),
            low_indices=low_indices.cpu(),
            high_indices=high_indices.cpu(),
            quantized_weight=quantized,
            in_features=self.in_features,
            out_features=self.out_features,
            group_size=self.group_size,
            stats={"low_rows": len(low_set), "high_rows": len(self.high_rows)},
        )
        return result, 0.0, 0.0
