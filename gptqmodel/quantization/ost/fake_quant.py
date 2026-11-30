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


# GPTQ stores group scales as FP16 and bounds them before encoding. Mirror the
# same floor so an all-zero group cannot divide by zero during optimization.
SCALE_FLOOR = 2.0**-24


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
    optimization graph. The returned tensor is ``weight + (grid - weight)``
    with the grid term detached, so the backward pass is the identity.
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

    groups, in_features, pad = _grouped_weight(weight, group_size)
    maxq = (1 << bits) - 1
    # GPTQ's symmetric grid is centered on the midpoint code, so the fitted
    # range is [-amax, amax] with a full 2**bits - 1 step count. This holds for
    # the per-row (`group_size == -1`) and grouped layouts alike.
    amax = groups.abs().amax(dim=-1, keepdim=True)
    scale = (2.0 * amax / maxq).clamp_min(SCALE_FLOOR)
    zero = float(1 << (bits - 1))
    codes = (torch.round(groups / scale) + zero).clamp(0, maxq) - zero
    grid = codes * scale
    if pad:
        grid = grid.reshape(weight.shape[0], -1)[:, :in_features]
    else:
        grid = grid.reshape(weight.shape)

    return weight + (grid - weight).detach()


__all__ = ["SCALE_FLOOR", "fake_quantize_weight"]
