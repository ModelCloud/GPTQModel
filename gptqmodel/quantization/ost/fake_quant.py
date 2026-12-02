# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Straight-through weight quantization used by the OSTQuant optimization.

The transformation stage needs a differentiable view of the grid the final
GPTQ solve will use. This module mirrors the GPTQ weight-grid convention in
``gptqmodel.quantization.quantizer``: one affine grid per output row
(``group_size == -1``) or per row and input group, where the symmetric request
uses GPTQ's midpoint zero point ``2 ** (bits - 1)`` and the full
``2 ** bits - 1`` code range. When ``mse > 0`` the grid is selected with the
same shrink search the solver runs, so training and the final solve see one
grid.

Only the gradient is straight-through; the forward value is the exact grid
reconstruction the final quantizer will produce for the same source weight.
"""

from __future__ import annotations

import math

import torch

from ..quantizer import (
    MSE_SHRINK_GRID,
    MSE_SHRINK_MAXSHRINK,
    SCALE_STORAGE_FLOOR,
    FitLimits,
    _affine_scale,
    _finite_code_bounds,
    _mse_shrink_candidates,
    _mse_shrink_grid,
    quantize,
)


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


def _fake_quant_flat(
    flat: torch.Tensor,
    *,
    bits: int,
    mse: float,
    grid_budget: int | None,
    limits: FitLimits,
) -> torch.Tensor:
    """Fit and quantize one ``(rows, width)`` lane batch."""

    maxq = (1 << bits) - 1
    # The solver keeps ``maxq`` as a 0-D tensor and divides by it. On some
    # accelerators scalar and tensor division round differently, so use the
    # same operand here to keep the fitted grid bitwise-identical.
    maxq_tensor = torch.tensor(maxq, dtype=torch.int64, device=flat.device)
    # Fit in the GPTQ solver's working dtype and exclude codes whose
    # reconstruction would overflow the source dtype when narrowed.
    amax = flat.abs().amax(dim=-1, keepdim=True)
    amax = torch.where(amax == 0, 1.0, amax)
    scale = _affine_scale(-amax, amax, maxq_tensor).clamp_min(limits.scale_floor)
    zero = torch.full_like(scale, 1 << (bits - 1))
    if mse > 0.0:
        scale_1d = scale.squeeze(-1)
        zero_1d = zero.squeeze(-1)
        candidates = _mse_shrink_candidates(
            -amax.squeeze(-1),
            amax.squeeze(-1),
            maxq=maxq_tensor,
            maxq_value=maxq,
            grid=MSE_SHRINK_GRID,
            maxshrink=MSE_SHRINK_MAXSHRINK,
            groupwise=False,
            sym=True,
            zero=zero_1d,
            scale_min=limits.scale_floor,
        )
        if candidates is not None:
            scales, zeros = candidates
            scale_1d, zero_1d = _mse_shrink_grid(
                flat,
                scales,
                zeros,
                float(mse),
                maxq_value=maxq,
                groupwise=False,
                guard_zero_scale=True,
                scale=scale_1d,
                zero=zero_1d,
                value_limit=limits.max_abs_value,
                grid_budget=grid_budget,
            )
            scale = scale_1d.unsqueeze(-1)
            zero = zero_1d.unsqueeze(-1)
    code_lo, code_hi = _finite_code_bounds(scale, zero, maxq, False, limits.max_abs_value)
    return quantize(flat, scale, zero, maxq, False, code_lo=code_lo, code_hi=code_hi)


def fake_quantize_weight(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    sym: bool = True,
    mse: float = 0.0,
    grid_budget: int | None = None,
) -> torch.Tensor:
    """Return the GPTQ grid reconstruction of ``weight`` with an STE gradient.

    ``weight`` may be a plain tensor or a parameter that is part of the
    optimization graph. The grid is computed from detached weights, and
    adding the zero-valued difference from those weights gives an identity
    gradient without changing the rounded reconstruction.

    ``mse`` is the shrink-search exponent and ``grid_budget`` its per-chunk
    workspace bound; both are the values the final GPTQ solve reads from the
    same configuration. With ``mse == 0`` this is the plain GPTQ grid.
    """

    if isinstance(bits, bool) or not isinstance(bits, int) or bits < 2:
        raise ValueError(f"OSTQuant fake quantization requires an integer bits >= 2, got {bits!r}.")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size == 0 or group_size < -1:
        raise ValueError(f"OSTQuant fake quantization requires group_size == -1 or > 0, got {group_size!r}.")
    if not isinstance(sym, bool):
        raise ValueError(f"OSTQuant fake quantization requires a bool `sym`, got {sym!r}.")
    if not sym:
        raise NotImplementedError("OSTQuant fake quantization supports symmetric weights only.")
    if isinstance(mse, bool) or not isinstance(mse, (int, float)) or not math.isfinite(float(mse)) or mse < 0:
        raise ValueError(f"OSTQuant fake quantization requires a finite mse >= 0, got {mse!r}.")
    if grid_budget is not None and (
        isinstance(grid_budget, bool) or not isinstance(grid_budget, int) or grid_budget < 0
    ):
        raise ValueError(
            "OSTQuant fake quantization requires grid_budget to be None or an integer >= 0, "
            f"got {grid_budget!r}."
        )
    if bits >= 16 or weight.numel() == 0:
        return weight
    if weight.dim() != 2:
        raise ValueError(f"OSTQuant fake quantization expects a 2-D weight, got {tuple(weight.shape)}.")

    detached = weight.detach()
    groups, in_features, pad = _grouped_weight(detached.float(), group_size)
    limits = FitLimits.for_dtype(weight.dtype)
    grid = _fake_quant_flat(
        groups.reshape(-1, groups.shape[-1]),
        bits=bits,
        mse=mse,
        grid_budget=grid_budget,
        limits=limits,
    ).reshape(groups.shape)
    if pad:
        grid = grid.reshape(weight.shape[0], -1)[:, :in_features]
    else:
        grid = grid.reshape(weight.shape)

    return grid.to(weight.dtype) + (weight - detached)


__all__ = ["SCALE_FLOOR", "fake_quantize_weight"]
