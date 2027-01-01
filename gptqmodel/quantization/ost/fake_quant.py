# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Straight-through weight quantization used by the OSTQuant optimization.

The transformation stage needs a differentiable view of the grid the final
GPTQ solve will use. This module mirrors the GPTQ weight-grid convention in
``gptqmodel.quantization.quantizer``: one affine grid per output row
(``group_size == -1``) or per row and input group, where the symmetric request
uses GPTQ's midpoint zero point ``2 ** (bits - 1)`` and the full
``2 ** bits - 1`` code range. When ``mse > 0`` the grid is selected with the
same shrink search the solver runs on its input groups.

Only the gradient is straight-through; the forward value is the exact grid
reconstruction the final quantizer will produce for the same source weight.
"""

from __future__ import annotations

import math

import torch

from ..config import MSEConfig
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
_FAKE_QUANT_CHUNK_ELEMENTS = 4 * 1024 * 1024
_FAKE_QUANT_MSE_BUDGET_BYTES = 32 * 1024 * 1024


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


def _fake_quant_groups(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    mse: float,
    grid_budget: int | None,
) -> torch.Tensor:
    rows, columns = weight.shape
    group_width = columns if group_size == -1 else min(group_size, columns)
    full_groups, tail_width = divmod(columns, group_width)
    limits = FitLimits.for_dtype(weight.dtype)
    solver_budget = grid_budget
    if mse > 0.0:
        budget = MSEConfig.resolve_grid_budget_bytes(grid_budget, weight.device)
        if grid_budget is None:
            # The training grid search keeps its candidate workspace bounded
            # without changing candidate order or the selected winner.
            budget = min(budget, _FAKE_QUANT_MSE_BUDGET_BYTES)
            solver_budget = budget

    element_budget = _FAKE_QUANT_CHUNK_ELEMENTS
    if not weight.is_contiguous() or weight.numel() <= element_budget:
        # Small or strided inputs keep the previous column-chunk path: widen
        # once, then split on the source strides so reductions keep their order.
        working = weight.float()
        groups_per_chunk = full_groups
        if mse > 0.0:
            candidate_count = int(MSE_SHRINK_GRID * MSE_SHRINK_MAXSHRINK)
            group_bytes = rows * max(group_width, candidate_count) * working.element_size()
            groups_per_chunk = max(1, min(full_groups, budget // group_bytes))
            if 0 < working.stride(0) < working.stride(1):
                # Keep the solver's column-major reduction order for these views.
                groups_per_chunk = 1

        full_chunks, remaining_groups = divmod(full_groups, groups_per_chunk)
        chunk_widths = [groups_per_chunk * group_width] * full_chunks
        if remaining_groups:
            chunk_widths.append(remaining_groups * group_width)
        if tail_width:
            # Padding changes the reduction order of near-tied candidate scores.
            chunk_widths.append(tail_width)

        result = torch.empty_like(weight) if len(chunk_widths) > 1 else None
        offset = 0
        for chunk in working.split(chunk_widths, dim=1):
            flat = chunk.reshape(-1, min(group_width, chunk.shape[1]))
            fitted = _fake_quant_flat(
                flat, bits=bits, mse=mse, grid_budget=solver_budget, limits=limits,
            ).reshape(chunk.shape)
            if result is None:
                return fitted.to(weight.dtype)
            end = offset + chunk.shape[1]
            result[:, offset:end].copy_(fitted)
            offset = end
        return result

    # Contiguous row-major weights are split by complete input groups and
    # bounded rows.  Every row/group is independent, so the tile width does not
    # change the fitted grid or the quantized result.
    groups_per_chunk = full_groups
    if mse > 0.0:
        candidate_count = int(MSE_SHRINK_GRID * MSE_SHRINK_MAXSHRINK)
        # Account for both a full candidate's residuals and the scale table.
        # A single input group is the minimum, as in the GPTQ solve.
        work_bytes = torch.empty((), dtype=torch.float32).element_size()
        group_bytes = rows * max(group_width, candidate_count) * work_bytes
        groups_per_chunk = max(
            1 if full_groups else 0,
            min(full_groups, budget // max(group_bytes, 1)),
        )
    if element_budget is not None:
        groups_per_chunk = max(
            1 if full_groups else 0,
            min(groups_per_chunk, element_budget // max(1, rows * group_width)),
        )

    column_chunks: list[tuple[int, int, int]] = []
    offset = 0
    remaining_groups = full_groups
    while remaining_groups:
        groups = min(groups_per_chunk, remaining_groups)
        width = groups * group_width
        column_chunks.append((offset, offset + width, width))
        offset += width
        remaining_groups -= groups
    if tail_width:
        # The short tail keeps its actual width so its reduction order matches
        # the solver's group fit.
        column_chunks.append((offset, offset + tail_width, tail_width))

    work_items: list[tuple[int, int, int, int]] = []
    for column_start, column_end, column_width in column_chunks:
        row_chunk = max(1, min(rows, element_budget // max(1, column_width)))
        for row_start in range(0, rows, row_chunk):
            work_items.append(
                (row_start, min(rows, row_start + row_chunk), column_start, column_end)
            )

    def _fit_item(row_start: int, row_end: int, column_start: int, column_end: int) -> torch.Tensor:
        chunk = weight[row_start:row_end, column_start:column_end].to(
            dtype=torch.float32, memory_format=torch.contiguous_format
        )
        flat = chunk.reshape(-1, min(group_width, chunk.shape[1]))
        return _fake_quant_flat(
            flat, bits=bits, mse=mse, grid_budget=solver_budget, limits=limits,
        ).reshape(chunk.shape)

    if len(work_items) == 1:
        row_start, row_end, column_start, column_end = work_items[0]
        return _fit_item(row_start, row_end, column_start, column_end).to(weight.dtype)

    result = torch.empty_like(weight)
    for row_start, row_end, column_start, column_end in work_items:
        fitted = _fit_item(row_start, row_end, column_start, column_end)
        result[row_start:row_end, column_start:column_end].copy_(fitted)
    return result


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
    grid = _fake_quant_groups(
        detached, bits=bits, group_size=group_size, mse=mse, grid_budget=grid_budget,
    )
    # Add the straight-through residual in bounded row chunks. The old
    # ``grid.add_(weight - detached)`` expression materialized a second
    # full-size plane equal to the projection beside the grid and source.
    rows, columns = weight.shape
    chunk_rows = max(
        1, min(rows, _FAKE_QUANT_CHUNK_ELEMENTS // max(1, columns))
    )
    for start in range(0, rows, chunk_rows):
        end = min(rows, start + chunk_rows)
        delta = weight[start:end] - detached[start:end]
        grid[start:end].add_(delta)
        del delta
    return grid


__all__ = ["SCALE_FLOOR", "fake_quantize_weight"]
