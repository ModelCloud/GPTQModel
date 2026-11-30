# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Straight-through weight quantization used by the OSTQuant optimization.

The transformation stage needs a differentiable view of the grid the final
GPTQ solve will use. This module mirrors the GPTQ weight-grid convention in
``gptqmodel.quantization.quantizer`` without the optional MSE shrink search:
one affine grid per output row (``group_size == -1``) or per row and input
group, where the symmetric request uses GPTQ's midpoint zero point
``2 ** (bits - 1)`` and the full ``2 ** bits - 1`` code range.

Only the gradient is straight-through; the forward value is the exact grid
reconstruction the final quantizer will produce for the same source weight.
"""

from __future__ import annotations

import torch

from ..quantizer import SCALE_STORAGE_FLOOR, FitLimits, _affine_scale, _finite_code_bounds, quantize


SCALE_FLOOR = SCALE_STORAGE_FLOOR


def _grouped_weight(weight: torch.Tensor, group_size: int):
    out_features, in_features = weight.shape
    if group_size == -1:
        return weight.reshape(out_features, 1, in_features), in_features, 0
    remainder = in_features % group_size
    pad = 0 if remainder == 0 else group_size - remainder
    if pad:
        weight = torch.nn.functional.pad(weight, (0, pad))
    return weight.reshape(out_features, -1, group_size), in_features, pad


def fake_quantize_weight(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    sym: bool = True,
) -> torch.Tensor:
    """Return the GPTQ grid reconstruction of ``weight`` with an STE gradient.

    ``weight`` may be a plain tensor or a parameter that is part of the
    optimization graph. The grid is computed from detached weights, and
    adding the zero-valued difference from those weights gives an identity
    gradient without changing the rounded reconstruction.
    """

    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 2:
        raise ValueError(f"OSTQuant fake quantization requires an integer bits >= 2, got {bits!r}.")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size == 0 or group_size < -1:
        raise ValueError(f"OSTQuant fake quantization requires group_size == -1 or > 0, got {group_size!r}.")
    if not isinstance(sym, bool):
        raise ValueError(f"OSTQuant fake quantization requires a bool `sym`, got {sym!r}.")
    if not sym:
        raise NotImplementedError("OSTQuant fake quantization supports symmetric weights only.")
    if bits >= 16 or weight.numel() == 0:
        return weight
    if weight.dim() != 2:
        raise ValueError(f"OSTQuant fake quantization expects a 2-D weight, got {tuple(weight.shape)}.")

    detached = weight.detach()
    groups, in_features, pad = _grouped_weight(detached.float(), group_size)
    maxq = (1 << bits) - 1
    # Fit in the GPTQ solver's working dtype and exclude codes whose
    # reconstruction would overflow the source dtype when narrowed.
    amax = groups.abs().amax(dim=-1, keepdim=True)
    amax = torch.where(amax == 0, 1.0, amax)
    limits = FitLimits.for_dtype(weight.dtype)
    scale = _affine_scale(-amax, amax, maxq).clamp_min(limits.scale_floor)
    zero = torch.full_like(scale, 1 << (bits - 1))
    code_lo, code_hi = _finite_code_bounds(scale, zero, maxq, False, limits.max_abs_value)
    grid = quantize(groups, scale, zero, maxq, False, code_lo=code_lo, code_hi=code_hi)
    if pad:
        grid = grid.reshape(weight.shape[0], -1)[:, :in_features]
    else:
        grid = grid.reshape(weight.shape)

    return grid.to(weight.dtype) + (weight - detached)


__all__ = ["SCALE_FLOOR", "fake_quantize_weight"]
