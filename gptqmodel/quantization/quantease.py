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
from .quantizer import _neutralize_dead_columns, _replace_zero_scale


log = setup_logger()

#: The reference implementation skips projection every third iteration during
#: its first 26 iterations, but always projects on the final iteration. Keeping
#: this as a named helper makes the schedule independently testable.
_RELAXED_MODULO = 3
_RELAXED_FIRST_REMAINDER = 1
_RELAXED_MAX_ROUND = 25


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

    delta = weight - quantized
    return 0.5 * (delta * (delta @ hessian)).sum()


def _column_tensors(
    grid: QuantEaseGrid,
    rows: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Broadcast one group's grid tensors onto the solver's working axis."""

    def rows_of(value: Optional[torch.Tensor], fallback: Optional[torch.Tensor] = None) -> torch.Tensor:
        if value is None:
            return fallback.to(device=device, dtype=dtype)
        value = value.to(device=device, dtype=dtype)
        if value.numel() == 1:
            return value.reshape(1).expand(rows)
        return value.reshape(rows)

    scale = rows_of(grid.scale)
    zero = rows_of(grid.zero, torch.zeros(rows, device=device, dtype=dtype))
    scale, zero = _replace_zero_scale(scale, zero)
    lo = rows_of(grid.code_lo, torch.zeros(rows, device=device, dtype=dtype))
    hi = rows_of(grid.code_hi, torch.full((rows,), float(grid.maxq), device=device, dtype=dtype))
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
    dead_columns: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the cyclic coordinate-descent sweep and return the decoded weights.

    ``weight`` is ``[out_features, in_features]`` and ``hessian`` is
    ``X^T X``. All columns must be covered by exactly one grid. The sweep
    maintains ``(B - W) H`` with a rank-one update after each column change, so it
    performs one matrix-vector-sized outer product per column rather than
    recomputing the full product.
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
    w = weight.to(dtype=work_dtype, device=device)
    sigma = hessian.to(dtype=work_dtype, device=device)
    b = w.clone()

    diagonal = sigma.diagonal()
    if dead_columns is None:
        dead = (diagonal <= 0) | ~torch.isfinite(diagonal)
    else:
        dead = dead_columns.to(device=device, dtype=torch.bool)
    # Shift the mask to the host once so the sweep can enqueue column updates
    # without a device synchronization for each scalar branch.
    dead_by_column = dead.tolist()

    params = [None] * columns
    for grid in ordered:
        scale, zero, lo, hi = _column_tensors(grid, rows, device, work_dtype)
        for column in range(grid.start, grid.end):
            params[column] = (scale, zero, lo, hi)

    # B starts at W, so the residual product starts at zero. Accumulating
    # it directly preserves corrections that would disappear in B H - W H.
    residual_product = torch.zeros_like(b)

    for round_index in range(rounds):
        skip = quantease_skips_projection(round_index, rounds, bool(relax_projection))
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
            residual_product.addr_(delta, sigma[column])

    return b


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
            live_mean = (
                original_diagonal[live_columns].mean()
                if bool(live_columns.any())
                else original_diagonal.mean()
            )

            permutation = None
            if self.qcfg.desc_act:
                # The deterministic ordering contract applies to every
                # quantization permutation, including activation ordering.
                permutation = torch.argsort(original_diagonal, descending=True, stable=True)

            # Neutralize calibration-dead columns before fitting the grids so
            # their raw weights cannot set the group range. Only live columns
            # contribute to the damping mean. An all-dead module keeps its
            # existing RTN-like behavior instead of zeroing the whole layer.
            if bool(dead_columns.any()) and bool(live_columns.any()):
                helper_dead = _neutralize_dead_columns(hessian, weight)
                extra_dead = dead_columns & ~helper_dead
                if bool(extra_dead.any()):
                    hessian.diagonal().masked_fill_(extra_dead, live_mean)
                    weight.masked_fill_(extra_dead.unsqueeze(0), 0.0)

            if permutation is not None:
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
                quantized = quantized[:, inverse]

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
