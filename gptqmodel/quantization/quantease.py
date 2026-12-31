# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""QuantEase cyclic coordinate-descent weight quantizer.

Clean-room implementation of the plain solver in "QuantEase: Optimization-based
Quantization for Language Models" (arXiv:2309.01885v2, §3). The layer objective
is ``||(W - Wq) X||_F^2``; each input column is updated in order by replacing it
with its exact one-dimensional grid minimizer while all other columns stay
fixed. The solver starts from the unquantized weight and reuses GPTQ's fitted
affine grids and packed checkpoint layout.

The outlier-aware variant needs a residual sparse payload and a matching
inference decoder, so this module intentionally implements only the plain
solver. No reference implementation code is copied.
"""

from __future__ import annotations

import contextlib
import copy
import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from .config import FallbackStrategy, QuantEaseConfig
from .gptq import GPTQ
from .quantizer import _replace_zero_scale


log = setup_logger()

#: The reference implementation skips projection every third iteration during
#: its first 26 iterations, but always projects on the final iteration. Keeping
#: this as a named helper makes the schedule independently testable.
_RELAXED_MODULO = 3
_RELAXED_FIRST_REMAINDER = 1
_RELAXED_MAX_ROUND = 25

# Row-chunk element budgets for the transient working planes.  Each solver
# chunk owns one ``[chunk_rows, columns]`` copy and residual plane, and each
# objective chunk owns its delta, Gram product and weighted product planes.
_SOLVER_CHUNK_ELEMENTS = 10_000_000
_OBJECTIVE_CHUNK_ELEMENTS = 2_000_000
_PERMUTE_CHUNK_ELEMENTS = 4_000_000


@dataclass(frozen=True)
class QuantEaseGrid:
    """One input-column group's affine grid for the coordinate sweep."""

    start: int
    end: int
    scale: torch.Tensor
    zero: torch.Tensor
    maxq: int
    code_lo: Optional[torch.Tensor] = None
    code_hi: Optional[torch.Tensor] = None


def quantease_skips_projection(round_index: int, rounds: int, relax_projection: bool) -> bool:
    """Return whether ``round_index`` uses the relaxed continuous update.

    The reference implementation omits quantization on zero-based iterations
    ``1 mod 3`` up to and including iteration 25, except for the last round.
    The final round therefore always lands on the grid.
    """

    if not relax_projection or rounds <= 0:
        return False
    return (
        round_index % _RELAXED_MODULO == _RELAXED_FIRST_REMAINDER
        and round_index <= _RELAXED_MAX_ROUND
        and round_index != rounds - 1
    )


def quantease_objective(
    weight: torch.Tensor,
    quantized: torch.Tensor,
    hessian: torch.Tensor,
) -> torch.Tensor:
    """Return the half-scaled Hessian-weighted reconstruction error."""

    if (
        weight.dim() == 2
        and quantized.shape == weight.shape
        and hessian.dim() == 2
        and hessian.shape[0] == weight.shape[1]
    ):
        rows, columns = weight.shape
        if rows == 0:
            delta = weight - quantized
            return 0.5 * (delta * (delta @ hessian)).sum()
        chunk_rows = _row_chunk_size(rows, columns, _OBJECTIVE_CHUNK_ELEMENTS)
        total = None
        for start in range(0, rows, chunk_rows):
            end = min(rows, start + chunk_rows)
            delta = weight[start:end] - quantized[start:end]
            part = (delta * (delta @ hessian)).sum()
            total = part if total is None else total + part
            del delta
        return 0.5 * total
    delta = weight - quantized
    return 0.5 * (delta * (delta @ hessian)).sum()


def _row_chunk_size(rows: int, columns: int, budget: int) -> int:
    """Return balanced row chunks whose planes stay within ``budget`` elements."""

    if rows <= 0:
        return 1
    total = int(rows) * max(1, int(columns))
    if total <= budget:
        return int(rows)
    chunks = (total + int(budget) - 1) // int(budget)
    return max(1, (int(rows) + chunks - 1) // chunks)


def _reorder_columns_inplace(tensor: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Reorder columns to ``tensor[:, order]`` with a bounded staging chunk."""

    if not tensor.is_contiguous():
        return tensor[:, order]
    rows, columns = tensor.shape
    chunk_rows = _row_chunk_size(rows, columns, _PERMUTE_CHUNK_ELEMENTS)
    for start in range(0, rows, chunk_rows):
        end = min(rows, start + chunk_rows)
        tensor[start:end] = tensor[start:end][:, order]
    return tensor


def _column_tensors(
    grid: QuantEaseGrid,
    rows: int,
    device: torch.device,
    dtype: torch.dtype,
    start: int = 0,
    end: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Broadcast one group's grid tensors onto a row span of the solver axis."""

    end = rows if end is None else end
    span = end - start

    def rows_of(value: Optional[torch.Tensor], fallback: Optional[torch.Tensor] = None) -> torch.Tensor:
        if value is None:
            return fallback.to(device=device, dtype=dtype)
        if value.numel() == 1:
            return value.to(device=device, dtype=dtype).reshape(1).expand(span)
        return value.reshape(rows)[start:end].to(device=device, dtype=dtype)

    scale = rows_of(grid.scale)
    zero = rows_of(grid.zero, torch.zeros(span, device=device, dtype=dtype))
    scale, zero = _replace_zero_scale(scale, zero)
    lo = rows_of(grid.code_lo, torch.zeros(span, device=device, dtype=dtype))
    hi = rows_of(grid.code_hi, torch.full((span,), float(grid.maxq), device=device, dtype=dtype))
    return scale, zero, lo, hi


def _project_column(
    values: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
) -> torch.Tensor:
    """Project one column onto its affine grid with round-to-even codes."""

    codes = torch.round(values / scale) + zero
    codes = torch.clamp(codes, min=lo, max=hi)
    return scale * (codes - zero)


def quantease_solve(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    grids: Sequence[QuantEaseGrid],
    *,
    rounds: int,
    relax_projection: bool,
    fixed_point_stop: bool = False,
    dead_columns: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the cyclic coordinate-descent sweep and return the decoded weights.

    ``weight`` is ``[out_features, in_features]`` and ``hessian`` is
    ``X^T X``. All columns must be covered by exactly one grid. The sweep
    maintains ``(B - W) H`` with a rank-one update after each column change, so it
    performs one matrix-vector-sized outer product per column rather than
    recomputing the full product. When ``fixed_point_stop`` is true and
    ``relax_projection`` is false, each row chunk can stop after a complete
    sweep leaves every coordinate unchanged and the residual product finite.
    """

    if rounds < 1:
        raise ValueError("QuantEase rounds must be positive")
    if weight.dim() != 2 or hessian.dim() != 2:
        raise ValueError("QuantEase requires 2-D weight and Hessian tensors")
    rows, columns = weight.shape
    if hessian.shape != (columns, columns):
        raise ValueError(
            f"QuantEase Hessian shape {tuple(hessian.shape)} does not match "
            f"weight columns {columns}"
        )
    if not grids:
        raise ValueError("QuantEase requires at least one quantization grid")

    ordered = sorted(grids, key=lambda grid: grid.start)
    cursor = 0
    for grid in ordered:
        if grid.start != cursor or grid.end <= grid.start or grid.end > columns:
            raise ValueError(
                "QuantEase grids must cover every input column exactly once in order"
            )
        cursor = grid.end
    if cursor != columns:
        raise ValueError("QuantEase grids do not cover the full input width")

    work_dtype = (
        torch.float64
        if weight.dtype is torch.float64 or hessian.dtype is torch.float64
        else torch.float32
    )
    device = weight.device
    # Read the Hessian one column at a time instead of casting a full plane.
    # When it already matches the working dtype and device, ``hessian[column]``
    # is a contiguous view with no allocation.
    cast_hessian = hessian.dtype is not work_dtype or hessian.device != device
    diagonal = hessian.diagonal().to(dtype=work_dtype, device=device)
    if dead_columns is None:
        dead = (diagonal <= 0) | ~torch.isfinite(diagonal)
    else:
        dead = dead_columns.to(device=device, dtype=torch.bool)
    # Shift the mask to the host once so the sweep can enqueue column updates
    # without a device synchronization for each scalar branch.
    dead_by_column = dead.tolist()
    has_dead = any(dead_by_column)

    # B starts at W, so the residual product starts at zero. Accumulating
    # it directly preserves corrections that would disappear in B H - W H.
    # Each row chunk runs the full sweep independently, which keeps the
    # working weight and residual planes bounded while preserving the
    # per-row arithmetic exactly.
    result = torch.empty((rows, columns), dtype=work_dtype, device=device)
    chunk_rows = _row_chunk_size(rows, columns, _SOLVER_CHUNK_ELEMENTS)
    stop_at_fixed_point = (
        bool(fixed_point_stop) and not relax_projection and rounds > 1
    )
    for row_start in range(0, rows, chunk_rows):
        row_end = min(rows, row_start + chunk_rows)
        # The output plane doubles as the chunk's working weight, so no
        # second full-size copy is held beside it.
        b = result[row_start:row_end]
        b.copy_(weight[row_start:row_end])
        w = (
            weight[row_start:row_end].to(device=device, dtype=work_dtype, copy=True)
            if has_dead
            else None
        )
        residual_product = torch.zeros_like(b)
        params = [None] * columns
        for grid in ordered:
            scale, zero, lo, hi = _column_tensors(
                grid, rows, device, work_dtype, row_start, row_end
            )
            for column in range(grid.start, grid.end):
                params[column] = (scale, zero, lo, hi)

        changed_rows = (
            torch.empty(row_end - row_start, dtype=torch.bool, device=device)
            if stop_at_fixed_point
            else None
        )
        delta_changed = (
            torch.empty_like(changed_rows) if stop_at_fixed_point else None
        )
        for round_index in range(rounds):
            skip = quantease_skips_projection(round_index, rounds, bool(relax_projection))
            check_changes = stop_at_fixed_point and round_index + 1 < rounds
            if check_changes:
                changed_rows.fill_(False)
            for column in range(columns):
                scale, zero, lo, hi = params[column]
                if dead_by_column[column]:
                    # A calibration-dead column carries no signal; take its own
                    # RTN projection rather than dividing by a zero curvature.
                    new_column = _project_column(w[:, column], scale, zero, lo, hi)
                else:
                    target = b[:, column] - residual_product[:, column] / diagonal[column]
                    new_column = target if skip else _project_column(target, scale, zero, lo, hi)
                delta = new_column - b[:, column]
                b[:, column] = new_column
                sigma_column = hessian[column]
                if cast_hessian:
                    sigma_column = sigma_column.to(device=device, dtype=work_dtype)
                residual_product.addr_(delta, sigma_column)
                if check_changes:
                    torch.ne(delta, 0, out=delta_changed)
                    changed_rows.logical_or_(delta_changed)
            if check_changes and not bool(changed_rows.any().item()):
                # A zero delta can still change the residual via 0 * Inf.
                # Reduce the existing chunk without allocating a finite-value mask.
                residual_bound = torch.linalg.vector_norm(residual_product, ord=math.inf)
                if math.isfinite(residual_bound.item()):
                    break
        del b, w, residual_product, params, changed_rows, delta_changed

    return result


class QuantEase(GPTQ):
    """GPTQ-family layer solver using the QuantEase coordinate sweep."""

    def __init__(self, module: nn.Module, qcfg: Optional[QuantEaseConfig] = None, region_timer=None):
        if qcfg is None:
            qcfg = QuantEaseConfig()
        if not isinstance(qcfg, QuantEaseConfig):
            raise ValueError(
                "QuantEase requires a QuantEaseConfig; "
                f"got `{type(qcfg).__name__}`. Use `QuantizeConfig(method='quantease', ...)`."
            )
        super().__init__(module, qcfg=qcfg, region_timer=region_timer)
        self.quantease_diagnostics = None

    def _group_ranges(self) -> List[Tuple[int, int]]:
        group_size = self.qcfg.group_size
        if group_size is None or int(group_size) <= 0:
            return [(0, self.columns)]
        return [
            (start, min(start + int(group_size), self.columns))
            for start in range(0, self.columns, int(group_size))
        ]

    def _fit_grids(self, weight: torch.Tensor) -> List[QuantEaseGrid]:
        """Fit the per-group affine grids on the working weight."""

        probe = copy.deepcopy(self.quantizer)
        if int(getattr(probe, "_maxq_value", 0)) <= 0:
            probe.configure(perchannel=True)
        grids: List[QuantEaseGrid] = []
        for start, end in self._group_ranges():
            self._fit_weight_params(weight[:, start:end], probe)
            grids.append(
                QuantEaseGrid(
                    start=start,
                    end=end,
                    scale=probe.scale.detach().clone(),
                    zero=probe.zero.detach().clone(),
                    maxq=int(probe._maxq_value),
                    code_lo=None if probe.code_lo is None else probe.code_lo.detach().clone(),
                    code_hi=None if probe.code_hi is None else probe.code_hi.detach().clone(),
                )
            )
        return grids

    @torch.inference_mode()
    def _quantize_impl(self, blocksize: int = 128):
        if isinstance(self.module, nn.Embedding):
            return super()._quantize_impl(blocksize=blocksize)

        from ..utils.fallback import should_use_fallback

        if self.nsamples == 0 or should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        ):
            return super()._quantize_impl(blocksize=blocksize)

        start_time = time.time()
        target_device = getattr(self.module, "target_device", None)
        result_device = torch.device(self.module.weight.data.device)
        self.finalize_hessian(target_device=target_device)
        self._release_deferred_hessian_sources()
        if self.H is None:
            raise RuntimeError(f"QuantEase: module `{self.name}` has no captured Hessian.")

        module_copy = self.module_copy
        self.module_copy = None
        damping = float(self.qcfg.damp_percent)

        def solve():
            hessian = self.H
            weight = (
                self.clone_module(device=hessian.device)
                if module_copy is None
                else safe_move_to(module_copy, hessian.device)
            )

            original_diagonal = hessian.diagonal().clone()
            dead_columns = (original_diagonal <= 0) | ~torch.isfinite(original_diagonal)
            live_columns = ~dead_columns

            permutation = None
            if self.qcfg.desc_act:
                # The deterministic ordering contract applies to every
                # quantization permutation, including activation ordering.
                permutation = torch.argsort(original_diagonal, descending=True, stable=True)

            # Keep the captured Hessian and source weight intact for CPU retry.
            # An all-dead module retains its weight-range fallback.
            if bool(dead_columns.any()) and bool(live_columns.any()):
                if module_copy is None:
                    weight.masked_fill_(dead_columns.unsqueeze(0), 0.0)
                else:
                    weight = weight.masked_fill(dead_columns.unsqueeze(0), 0.0)

            if damping > 0.0:
                live_mean = original_diagonal.masked_fill(dead_columns, 0.0).sum()
                live_mean = live_mean / live_columns.sum().clamp_min(1)

            if permutation is not None:
                if module_copy is None:
                    weight = _reorder_columns_inplace(weight, permutation)
                else:
                    weight = weight[:, permutation]
                hessian = hessian[permutation[:, None], permutation]
                dead_columns = dead_columns[permutation]

            if damping > 0.0:
                if permutation is None:
                    hessian = hessian.clone()
                hessian.diagonal().add_(damping * live_mean)

            grids = self._fit_grids(weight)

            autocast_ctx = (
                torch.autocast(device_type=hessian.device.type, enabled=False)
                if torch.amp.is_autocast_available(hessian.device.type)
                else contextlib.nullcontext()
            )
            with autocast_ctx:
                quantized = quantease_solve(
                    weight,
                    hessian,
                    grids,
                    rounds=self.qcfg.rounds,
                    relax_projection=self.qcfg.relax_projection,
                    fixed_point_stop=self.qcfg.fixed_point_stop,
                    dead_columns=dead_columns,
                )
                # GPTQ capture scales the Gram by 2 / nsamples already.
                loss = quantease_objective(weight, quantized, hessian)
            return quantized, grids, permutation, float(loss.item())

        def prepare_cpu(device):
            self.H = safe_move_to(self.H, device)

        try:
            (quantized, grids, permutation, avg_loss), _ = self._run_with_accelerator_oom_cpu_fallback(
                solve, source_device=self.H.device, stage="QuantEase solve", prepare_cpu=prepare_cpu
            )
            if not math.isfinite(avg_loss) or not bool(torch.isfinite(quantized).all()):
                log.warn(
                    "QuantEase: module `%s` -> non-finite reconstruction; using GPTQ RTN fallback.",
                    self.name,
                )
                del quantized, grids
                self.H = None
                result = self._fallback_quantize(FallbackStrategy.RTN, blocksize)
                if not bool(torch.isfinite(result[0]).all()):
                    self.release_replay_pack()
                    raise ValueError(f"QuantEase: module `{self.name}` produced non-finite RTN weights.")
                return result

            if permutation is not None:
                inverse = torch.argsort(permutation, stable=True)
                quantized = _reorder_columns_inplace(quantized, inverse)

            group_size = (
                self.columns
                if self.qcfg.group_size is None or int(self.qcfg.group_size) <= 0
                else int(self.qcfg.group_size)
            )
            g_idx = torch.arange(self.columns, dtype=torch.int32, device=quantized.device) // group_size
            if permutation is not None:
                g_idx = g_idx[inverse]

            scale = torch.cat([grid.scale for grid in grids], dim=1)
            zero = torch.cat([grid.zero for grid in grids], dim=1)

            if self._tp_pad_cols:
                valid_columns = self._original_columns
                quantized = quantized[:, :valid_columns]
                g_idx = g_idx[:valid_columns]
                scale = self.truncate_last_dim(scale, valid_columns)
                zero = self.truncate_last_dim(zero, valid_columns)

            quantized = self._narrow_reconstruction(quantized)
            scale, zero = self._sanitize_scale_and_log(scale, zero)
            quantized = safe_move_to(quantized, result_device)

            duration = time.time() - start_time
            return (
                quantized,
                scale,
                zero,
                g_idx,
                duration,
                avg_loss,
                damping,
                self.nsamples,
            )
        finally:
            self.H = None


__all__ = [
    "QuantEase",
    "QuantEaseGrid",
    "quantease_objective",
    "quantease_skips_projection",
    "quantease_solve",
]
