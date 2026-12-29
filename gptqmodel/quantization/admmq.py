# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""ADMM-Q weight-only quantizer.

Clean-room implementation of the layer-wise solver introduced by Ryan Lucas,
Mehdi Makni, Xiang Meng, Adam Deng, and Rahul Mazumder in "ADMM-Q: An Improved
Hessian-based Weight Quantizer for Post-Training Quantization of Large Language
Models" (COLM 2026, arXiv:2605.11222; reference implementation:
https://github.com/mazumder-lab/admm-q).  No reference code is copied.

The layer objective is the same Hessian-weighted reconstruction error GPTQ
minimizes::

    1/2 * Tr((W - Wq) H (W - Wq)^T),   H = X^T X + damp * mean(diag(X^T X)) * I

ADMM-Q replaces GPTQ's greedy column sweep with an ADMM split between the
continuous Hessian-weighted update and the discrete quantization projection.
The grid starts share the prepared Hessian eigensystem and use two matrix
products per iteration. A guarded grid refresh and a pair-swap local
search refine the discrete solution.  The returned tensors use the ordinary
GPTQ checkpoint contract, so packing, saving and inference are unchanged.
"""

from __future__ import annotations

import copy
import math
import statistics
import time
from dataclasses import dataclass
from functools import cache
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch

from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from .config import ADMMQConfig, BaseQuantizeConfig, FallbackStrategy, mse_search_exponent
from .gptq import GPTQ
from .quantizer import _neutralize_dead_columns, quantize


log = setup_logger()


class _AdmmNumericalFailure(Exception):
    """Internal signal that one ADMM layer solve cannot produce a finite result.

    The caller keeps the GPTQ family's RTN quantization for that layer instead
    of aborting the whole model. ``reason`` is recorded in
    ``ADMMQ.admmq_diagnostics`` so a fallback layer stays distinguishable from
    a layer where the ADMM iterate simply did not beat its RTN baseline.
    """

    def __init__(
        self, reason: str, detail: str = "", *, iterations: Optional[int] = None, diagnostics: Optional[dict] = None
    ):
        self.reason = reason
        self.iterations = iterations
        self.diagnostics = diagnostics
        super().__init__(f"{reason}: {detail}" if detail else reason)


class _EighTiming:
    """Elapsed time for one eigendecomposition attempt.

    CUDA/HIP attempts record events on the current stream so timing does not
    add host synchronization around the factorization. The elapsed time is
    resolved when diagnostics are assembled, after the eigensolve completed.
    """

    __slots__ = ("_end_event", "_seconds", "_start_event", "_started")

    def __init__(self, *, cuda: bool) -> None:
        self._seconds: Optional[float] = None
        self._started: Optional[float] = None
        if cuda:
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()
        else:
            self._start_event = None
            self._end_event = None
            self._started = time.perf_counter()

    def stop(self) -> None:
        if self._start_event is None:
            self._seconds = time.perf_counter() - self._started
        else:
            self._end_event.record()

    def seconds(self) -> float:
        if self._seconds is None:
            # Diagnostics are assembled after the solve's host-side checks
            # have already retired the end event. Only a failed factorization
            # can still be in flight here.
            if not self._end_event.query():
                self._end_event.synchronize()
            self._seconds = self._start_event.elapsed_time(self._end_event) / 1000.0
        return self._seconds


def _eigh_seconds(durations: Sequence[_EighTiming]) -> float:
    return sum(duration.seconds() for duration in durations)


#: Penalty growth is capped so a very long run cannot overflow the schedule.
RHO_CAP = 1e6

#: Preconditioned condition-number thresholds for the paper's adaptive
#: penalty schedule. The reference implementation uses the same 5e4 gate for
#: PairSwap.
ILL_CONDITIONED_THRESHOLD = 5e4
ILL_CONDITIONED_SEVERE_THRESHOLD = 3e5

#: Penalty settings used for ill-conditioned layers.
ILL_CONDITIONED_RHO = 0.05
ILL_CONDITIONED_SEVERE_RHO = 0.01
ILL_CONDITIONED_RHO_UPDATE = 1.05

#: Row chunk used for the float64-scaled update; bounds the transient buffer.
_WORK_CHUNK_BYTES = 64 << 20

#: Runtime device types that provide the float64 ``torch.linalg.eigh`` used by
#: the ADMM-Q factorization: the host and the CUDA namespace (NVIDIA CUDA and
#: HIP). Every other family runs the solve on the host.
_SOLVE_DEVICE_TYPES = frozenset({"cpu", "cuda"})


def admm_rho_at(iteration: int, rho0: float, gamma: float, update_iter: int, cap: float = RHO_CAP) -> float:
    """Return the penalty used by ADMM iteration ``iteration`` (0-based).

    The penalty grows by ``gamma`` after every ``update_iter`` iterations,
    matching the paper's ``rho_{t+1} = update(rho_t)`` schedule.
    """

    if iteration < 0:
        raise ValueError("iteration must be non-negative")
    if update_iter < 1:
        raise ValueError("update_iter must be positive")
    exponent = iteration // update_iter
    if exponent == 0 or gamma == 1.0:
        return min(rho0, cap)
    log_rho = math.log(rho0)
    log_gamma = math.log(gamma)
    if log_gamma > 0.0 and exponent >= (math.log(cap) - log_rho) / log_gamma:
        return cap
    try:
        return min(rho0 * gamma**exponent, cap)
    except OverflowError:
        # The power can overflow even while its product with rho0 is finite.
        return min(math.exp(log_rho + exponent * log_gamma), cap)


def admm_penalty_schedule(
    condition_number: float,
    rho: float,
    rho_update: float,
    *,
    enabled: bool = True,
) -> Tuple[float, float]:
    """Return the initial penalty and growth for one layer.

    ADMM-Q's adaptive schedule replaces the configured values when the
    preconditioned Hessian is ill-conditioned: above ``5e4`` it starts at
    ``0.05`` and above ``3e5`` at ``0.01``, both growing by ``1.05``. The
    reference implementation applies this unconditionally; ``enabled=False``
    keeps the configured schedule for an ablation.
    """

    if not enabled or not condition_number > ILL_CONDITIONED_THRESHOLD:
        return float(rho), float(rho_update)
    initial = (
        ILL_CONDITIONED_SEVERE_RHO
        if condition_number > ILL_CONDITIONED_SEVERE_THRESHOLD
        else ILL_CONDITIONED_RHO
    )
    return float(initial), ILL_CONDITIONED_RHO_UPDATE


def projection_objective(target: torch.Tensor, projected: torch.Tensor) -> torch.Tensor:
    """Squared Frobenius distance of one projection (the D-update objective)."""

    return (target - projected).square().sum()


def refresh_accepts(new: float, old: float, rel_margin: float = 0.0) -> bool:
    """Whether a refreshed grid's projection is a strict enough improvement."""

    if rel_margin < 0.0:
        raise ValueError("rel_margin must be non-negative")
    return float(new) < float(old) * (1.0 - float(rel_margin))


def pairswap_delta(
    g1: torch.Tensor,
    g2: torch.Tensor,
    h11: torch.Tensor,
    h22: torch.Tensor,
    h12: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form loss change for the four sign combinations of one pair.

    ``g1``/``g2`` are the gradient entries of the two shifted rows (columns of
    the weight in the paper's layout), ``h`` the three Hessian entries and
    ``d1``/``d2`` the per-output-channel grid steps.  The returned values are
    changes of the same half-scaled objective the solver minimizes, in the
    order ``(+,+)``, ``(+,-)``, ``(-,+)`` and ``(-,-)``.
    """

    one_dim = g1.dim() == 1
    if one_dim:
        g1 = g1.reshape(-1, 1)
        g2 = g2.reshape(-1, 1)
        d1 = d1.reshape(-1, 1)
        d2 = d2.reshape(-1, 1)
    elif g1.dim() != 2:
        raise ValueError("pair-swap gradient entries must be 1-D or 2-D")

    d1_sq = d1 * d1
    d2_sq = d2 * d2
    cross = d1 * d2 * h12
    deltas: List[torch.Tensor] = []
    for sign1, sign2 in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
        deltas.append(
            -sign1 * d1 * g1
            + 0.5 * d1_sq * h11
            - sign2 * d2 * g2
            + 0.5 * d2_sq * h22
            + sign1 * sign2 * cross
        )
    if one_dim:
        deltas = [delta.reshape(-1) for delta in deltas]
    return tuple(deltas)


def _finite_diagnostic_values(values: Iterable[Any]) -> List[float]:
    return [
        float(value)
        for value in values
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ]


def _diagnostics_stats(values: Sequence[float]) -> Dict[str, Optional[float]]:
    """Return min/median/max over a sequence of finite values."""

    if not values:
        return {"min": None, "median": None, "max": None}
    return {
        "min": min(values),
        "median": float(statistics.median(values)),
        "max": max(values),
    }


def summarize_admmq_diagnostics(
    layers: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-module ADMM-Q diagnostics into one run summary.

    The summary names the modules that early-stopped, exhausted ``max_iter``,
    fell back to RTN, or accepted a grid refresh. Condition numbers and
    iteration counts are reported as finite min/median/max distributions; an
    infinite condition number is counted separately instead of poisoning the
    statistics. The float64 factorization wall time is summarized the same way,
    with a run total.
    """

    names = sorted(layers)
    solved = [
        name for name in names
        if layers[name].get("status", "solved") == "solved"
    ]
    # Classify by ``stop_reason`` rather than ``converged``: a numerical
    # failure records a fallback without a normal stop reason and must not be
    # counted as an exhausted iteration budget.
    early_stop = [
        name for name in solved
        if layers[name].get("stop_reason") == "early_stop"
    ]
    max_iter = [
        name for name in solved
        if layers[name].get("stop_reason") == "max_iter"
    ]
    rtn_fallback = [name for name in names if bool(layers[name].get("fallback_to_rtn"))]

    fallback_reasons: Dict[str, int] = {}
    for name in rtn_fallback:
        reason = layers[name].get("fallback_reason") or "unspecified"
        fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1

    refresh_attempted = [
        name for name in names
        if int(layers[name].get("refresh_attempts", 0) or 0) > 0
    ]
    refresh_accepted = [
        name for name in refresh_attempted
        if bool(layers[name].get("refresh_accepted"))
    ]
    pairswap_layers = [
        name for name in names
        if bool(layers[name].get("pairswap_ran"))
    ]
    pairswap_with_flips = [
        name for name in names
        if int(layers[name].get("pairswap_flips", 0) or 0) > 0
    ]

    condition_numbers = [layers[name].get("condition_number") for name in solved]
    iterations = [layers[name].get("iterations") for name in solved]
    nonfinite_condition_numbers = sum(
        1
        for value in condition_numbers
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and not math.isfinite(float(value))
    )
    grid_selected = []
    for name in solved:
        record = layers[name]
        candidates = record.get("grid_candidates")
        if candidates and "grid_selected" in record and record["grid_selected"] != candidates[0]:
            grid_selected.append(name)
    grid_gains = [layers[name].get("grid_selection_gain") for name in solved]
    eigh_seconds = _finite_diagnostic_values(layers[name].get("eigh_seconds") for name in solved)

    return {
        "layers": len(names),
        "solved": len(solved),
        "skipped": len(names) - len(solved),
        "early_stop_layers": early_stop,
        "max_iter_layers": max_iter,
        "rtn_fallback_layers": rtn_fallback,
        "rtn_fallback_reasons": dict(sorted(fallback_reasons.items())),
        "refresh_attempted": len(refresh_attempted),
        "refresh_accepted": len(refresh_accepted),
        "refresh_accepted_layers": refresh_accepted,
        "pairswap_layers": len(pairswap_layers),
        "pairswap_flips": sum(
            int(layers[name].get("pairswap_flips", 0) or 0) for name in names
        ),
        "pairswap_layers_with_flips": pairswap_with_flips,
        "condition_number": _diagnostics_stats(_finite_diagnostic_values(condition_numbers)),
        "condition_number_nonfinite": nonfinite_condition_numbers,
        "iterations": _diagnostics_stats(_finite_diagnostic_values(iterations)),
        "grid_selected_layers": grid_selected,
        "grid_selection_gain": _diagnostics_stats(_finite_diagnostic_values(grid_gains)),
        "eigh_seconds": _diagnostics_stats(eigh_seconds),
        "eigh_seconds_total": sum(eigh_seconds, 0.0),
    }


def admmq_diagnostics_alert(summary: Mapping[str, Any]) -> Optional[str]:
    """Return a one-line alert when a layer's solve degraded, else ``None``.

    ADMM-Q normally spends the whole iteration budget, so ``max_iter`` alone is
    not worth a log line. Only skipped modules, RTN fallbacks and non-finite
    condition numbers warrant a warning. The full record is available on
    ``model.admmq_diagnostics``.
    """

    skipped = int(summary.get("skipped") or 0)
    fallback = len(summary.get("rtn_fallback_layers") or ())
    nonfinite = int(summary.get("condition_number_nonfinite") or 0)
    if not (skipped or fallback or nonfinite):
        return None

    reasons = summary.get("rtn_fallback_reasons") or {}
    parts = [
        f"skipped={skipped}",
        f"rtn_fallback={fallback}",
        f"condition_number_nonfinite={nonfinite}",
    ]
    if reasons:
        parts.append(
            "reasons="
            + ",".join(f"{name}:{count}" for name, count in sorted(reasons.items()))
        )
    return " ".join(parts)


@dataclass
class _Grid:
    """One fitted quantization grid (per output channel) for a column range."""

    start: int
    end: int
    scale: torch.Tensor
    zero: torch.Tensor
    code_lo: Optional[torch.Tensor]
    code_hi: Optional[torch.Tensor]
    maxq: int


class ADMMQ(GPTQ):
    """ADMM-Q layer solver; a GPTQ-compatible weight quantizer.

    It reuses GPTQ's activation capture, damping/dead-column handling, tensor
    parallel padding, dtype narrowing and replay contract, and replaces only
    the weight solve.
    """

    def __init__(self, module: nn.Module, qcfg: Optional[BaseQuantizeConfig] = None, region_timer=None):
        if qcfg is None:
            qcfg = ADMMQConfig()
        if not isinstance(qcfg, ADMMQConfig):
            raise ValueError(
                "ADMMQ requires an ADMMQConfig; "
                f"got `{type(qcfg).__name__}`. Use `QuantizeConfig(method='admmq', ...)`."
            )
        super().__init__(module, qcfg=qcfg, region_timer=region_timer)
        self.admmq_diagnostics: Optional[dict] = None

    # ------------------------------------------------------------------
    # grid fitting / projection
    # ------------------------------------------------------------------

    def _group_ranges(self) -> List[Tuple[int, int]]:
        group_size = self.qcfg.group_size
        if group_size is None or int(group_size) <= 0:
            return [(0, self.columns)]
        return [(start, min(start + int(group_size), self.columns)) for start in range(0, self.columns, int(group_size))]

    def _fit_grids(self, weight: torch.Tensor, mse_norm: Optional[float] = None) -> List[_Grid]:
        """Fit one ``(scale, zero)`` grid per quantization group on ``weight``.

        ``mse_norm`` overrides the configured MSE shrink-search exponent for
        this fit. The initial-grid selector uses it to evaluate the amax and
        standard MSE grids without mutating the solver's config.
        """

        grids: List[_Grid] = []
        probe = copy.deepcopy(self.quantizer)
        if mse_norm is not None:
            probe.qcfg.mse.norm = mse_norm
        if int(getattr(probe, "_maxq_value", 0)) <= 0:
            probe.configure(perchannel=True)
        for start, end in self._group_ranges():
            self._fit_weight_params(weight[:, start:end], probe)
            grids.append(
                _Grid(
                    start=start,
                    end=end,
                    scale=probe.scale.detach().clone(),
                    zero=probe.zero.detach().clone(),
                    code_lo=None if probe.code_lo is None else probe.code_lo.detach().clone(),
                    code_hi=None if probe.code_hi is None else probe.code_hi.detach().clone(),
                    maxq=int(probe._maxq_value),
                )
            )
        return grids

    def _admm_weight_solve(
        self, weight: torch.Tensor, hessian: torch.Tensor, *, eigh_durations: List[_EighTiming]
    ) -> Tuple[torch.Tensor, List[_Grid]]:
        """Run the configured grid first, with an optional alternate standard grid."""

        mode = self.qcfg.grid_search
        primary_norm = mse_search_exponent(self.qcfg)
        norms = [primary_norm]
        if mode != "off" and primary_norm in (0.0, 2.0):
            norms.append(2.0 - primary_norm)

        # Both starts and the reported loss use the same damped Hessian.
        diagonal = hessian.diagonal()
        damp_percent = float(self.qcfg.damp_percent)
        damping = damp_percent * diagonal.mean()
        # The FP32 sum inside mean may overflow before damping would.
        recovered = (damp_percent * diagonal.mean(dtype=torch.float64)).to(diagonal.dtype)
        diagonal.add_(torch.where(torch.isfinite(damping), damping, recovered))

        # Reuse the preconditioned operands once a factorization succeeds.
        # Exceptions do not populate the cache, so an alternate start can retry.
        @cache
        def prepare_system():
            return self._prepare_admm_system(weight, hessian, eigh_durations=eigh_durations)

        evaluated = []
        objectives = {}
        failed_starts = []
        best = None
        last_failure = None
        for norm in norms:
            evaluated.append(norm)
            try:
                quantized, grids, diagnostics = self._admm_solve_with_norm(
                    weight, hessian, norm, prepare_system
                )
            except _AdmmNumericalFailure as exc:
                failed_starts.append({"mse_norm": norm, "reason": exc.reason})
                # Factorization and iteration frames hold large tensors.
                # Keep the failure details without keeping that workspace alive.
                exc.__traceback__ = None
                exc.__cause__ = None
                exc.__context__ = None
                last_failure = exc
                continue

            objective = diagnostics["final_objective"]
            objectives[norm] = objective
            # A strict comparison keeps the configured start on an exact tie.
            if best is None or objective < objectives[best[0]]:
                best = norm, quantized, grids, diagnostics
            if mode == "fallback" and not diagnostics["fallback_to_rtn"]:
                break

        grid_diagnostics = {"grid_candidates": evaluated, "grid_final_objectives": objectives}
        if failed_starts:
            grid_diagnostics["grid_failed_starts"] = failed_starts
        if best is None:
            last_failure.diagnostics = {**(last_failure.diagnostics or {}), **grid_diagnostics}
            raise last_failure

        best_norm, best_quantized, best_grids, best_diagnostics = best
        primary_objective = objectives.get(primary_norm, 0.0)
        gain = 0.0
        if primary_objective > 0.0:
            gain = (primary_objective - objectives[best_norm]) / primary_objective
        best_diagnostics.update(
            grid_diagnostics,
            grid_selected=best_norm,
            grid_selection_gain=gain,
            eigh_seconds=_eigh_seconds(eigh_durations),
        )
        self.admmq_diagnostics = best_diagnostics
        return best_quantized, best_grids

    @staticmethod
    def _project(weight: torch.Tensor, grids: Sequence[_Grid]) -> torch.Tensor:
        projected = torch.empty_like(weight)
        for grid in grids:
            projected[:, grid.start:grid.end] = quantize(
                weight[:, grid.start:grid.end],
                grid.scale,
                grid.zero,
                grid.maxq,
                False,
                code_lo=grid.code_lo,
                code_hi=grid.code_hi,
            )
        return projected

    def _objective(self, weight: torch.Tensor, quantized: torch.Tensor, hessian: torch.Tensor) -> torch.Tensor:
        delta = weight - quantized
        return 0.5 * (delta * (delta @ hessian)).sum()

    # ------------------------------------------------------------------
    # pair-swap local search
    # ------------------------------------------------------------------

    def _pairswap(self, weight: torch.Tensor, quantized: torch.Tensor, hessian: torch.Tensor, grids: Sequence[_Grid]) -> Tuple[torch.Tensor, int]:
        """Refine the projected solution with a greedy local search over column pairs.

        Each batch scores ``pairswap_pairs`` disjoint pairs, keeps the single
        pair with the largest total improvement, and applies its
        per-output-channel improving sign combination.  ``pairswap_batch``
        bounds the number of batches per round; the gradient is maintained
        with the rank-2 correction instead of being recomputed.
        """

        cfg = self.qcfg
        rounds = int(cfg.pairswap_rounds)
        count = min(max(1, int(cfg.pairswap_pairs)), self.columns // 2)
        if rounds <= 0 or count < 1:
            return quantized, 0

        device = quantized.device
        scale = torch.cat([grid.scale for grid in grids], dim=1)
        zero = torch.cat([grid.zero for grid in grids], dim=1)
        group_size = self.columns if int(cfg.group_size) <= 0 else int(cfg.group_size)
        code_lo = torch.cat(
            [grid.code_lo if grid.code_lo is not None else torch.zeros_like(grid.scale) for grid in grids],
            dim=1,
        )
        code_hi = torch.cat(
            [grid.code_hi if grid.code_hi is not None else torch.full_like(grid.scale, grid.maxq) for grid in grids],
            dim=1,
        )

        # Broadcast group metadata into the code buffer. The final partial
        # group needs its own view, since it has no padding in the source.
        full_groups, tail = divmod(self.columns, group_size)
        full_columns = full_groups * group_size
        code = torch.empty_like(quantized)
        grouped_shape = (quantized.shape[0], full_groups, group_size)
        grouped_code = code[:, :full_columns].view(grouped_shape)
        grouped_weight = quantized[:, :full_columns].view(grouped_shape)
        torch.div(grouped_weight, scale[:, :full_groups, None], out=grouped_code)
        grouped_code.round_().add_(zero[:, :full_groups, None])
        if tail:
            tail_code = code[:, full_columns:]
            torch.div(quantized[:, full_columns:], scale[:, -1:], out=tail_code)
            tail_code.round_().add_(zero[:, -1:])

        generator = torch.Generator(device="cpu").manual_seed(int(cfg.pairswap_seed))
        gradient = (weight - quantized) @ hessian
        batches_per_round = max(1, int(cfg.pairswap_batch))
        host_columns = torch.empty((batches_per_round, count, 2), dtype=torch.int64, device="cpu")
        flips = torch.zeros((), dtype=torch.int64, device=device)
        sign_table = torch.tensor(
            ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)),
            dtype=torch.float32,
            device=device,
        )

        for _ in range(rounds):
            # Preserve the seeded per-batch draws and stage only the used
            # prefixes. Each slice otherwise retains its full permutation.
            for batch_index in range(batches_per_round):
                host_columns[batch_index].copy_(
                    torch.randperm(self.columns, generator=generator, device="cpu")[: 2 * count].view(count, 2)
                )
            round_orders = host_columns.to(device)
            applied_any = torch.zeros((), dtype=torch.bool, device=device)
            for batch_index in range(batches_per_round):
                pairs = round_orders[batch_index]
                first = pairs[:, 0]
                second = pairs[:, 1]
                first_group = first // group_size
                second_group = second // group_size

                deltas = pairswap_delta(
                    gradient[:, first],
                    gradient[:, second],
                    hessian[first, first].unsqueeze(0),
                    hessian[second, second].unsqueeze(0),
                    hessian[first, second].unsqueeze(0),
                    scale[:, first_group],
                    scale[:, second_group],
                )
                up_first = code[:, first] < code_hi[:, first_group]
                down_first = code[:, first] > code_lo[:, first_group]
                up_second = code[:, second] < code_hi[:, second_group]
                down_second = code[:, second] > code_lo[:, second_group]
                valid = (
                    up_first & up_second,
                    up_first & down_second,
                    down_first & up_second,
                    down_first & down_second,
                )
                zero_delta = torch.zeros_like(deltas[0])
                masked = [torch.where(ok, delta, zero_delta) for ok, delta in zip(valid, deltas)]
                best_delta, best_combo = torch.stack(masked, dim=0).min(dim=0)
                gain = (-best_delta).relu().sum(dim=0)
                # Keep the first winner on ties and apply the selected pair
                # entirely on the device so the batch performs no host
                # synchronization.
                best_gain, pair_index = gain.max(dim=0)
                accepted = ~(best_gain <= 0.0)
                chosen_pair = torch.where(accepted, pair_index, torch.zeros_like(pair_index))
                selected = pairs.index_select(0, chosen_pair.view(1)).view(2)

                selected_delta = best_delta.index_select(1, chosen_pair.view(1)).squeeze(1)
                combo = best_combo.index_select(1, chosen_pair.view(1)).squeeze(1)
                improving = (selected_delta < 0.0) & accepted
                # Decode the updated integer codes. Repeatedly adding the
                # FP32 grid step would accumulate error in the replay weight.
                signs = sign_table.index_select(0, combo)
                code_columns = code.index_select(1, selected)
                code_columns.add_(torch.where(improving.unsqueeze(1), signs, 0.0))
                code.index_copy_(1, selected, code_columns)

                groups = selected // group_size
                old_columns = quantized.index_select(1, selected)
                new_columns = torch.where(
                    accepted,
                    scale.index_select(1, groups) * (code_columns - zero.index_select(1, groups)),
                    old_columns,
                )
                shifts = new_columns - old_columns
                quantized.index_copy_(1, selected, new_columns)
                hessian_rows = hessian.index_select(0, selected)
                gradient.addr_(shifts[:, 0], hessian_rows[0], alpha=-1.0)
                gradient.addr_(shifts[:, 1], hessian_rows[1], alpha=-1.0)
                # Accumulate on the device; the only host reads are one
                # round-activity check and the final flip count.
                flips += improving.sum()
                applied_any = applied_any | accepted
            if not bool(applied_any.item()):
                break

        return quantized, int(flips.item())

    # ------------------------------------------------------------------
    # solve
    # ------------------------------------------------------------------

    def _condition_number(self, eigenvalues: torch.Tensor) -> float:
        if eigenvalues.numel() == 0:
            return float("inf")
        # eigh returns the complete spectrum in ascending order. Dropping
        # null directions reports the condition of only the nonzero subspace
        # and can make a rank-deficient Hessian look perfectly conditioned.
        smallest, largest = eigenvalues[[0, -1]].tolist()
        if smallest <= 0.0:
            return float("inf")
        # Divide as Python doubles so a small positive eigenvalue is neither
        # floored nor subject to FP32 ratio overflow.
        return float(largest) / float(smallest)

    def _should_pairswap(self, condition_number: float) -> bool:
        cfg = self.qcfg
        mode = cfg.pairswap_mode
        if mode == "off" or int(cfg.pairswap_rounds) <= 0 or self.columns < 2:
            return False
        if mode == "always":
            return True
        return condition_number > float(cfg.pairswap_condition_threshold)

    def _prepare_admm_system(
        self,
        weight: torch.Tensor,
        hessian: torch.Tensor,
        *,
        eigh_durations: List[_EighTiming],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Prepare the system shared by the candidate grids for this layer attempt."""

        diagonal = hessian.diagonal()
        safe_diagonal = torch.where(diagonal > 0, diagonal, torch.ones_like(diagonal))
        sigma = safe_diagonal.rsqrt()
        column_sigma = sigma.unsqueeze(0)

        # Diagonal preconditioning: W' = W * Sigma^-1 and H' = Sigma H Sigma.
        hessian_scaled = hessian * sigma.unsqueeze(0) * sigma.unsqueeze(1)
        weight_scaled = weight / column_sigma
        hessian_weight = weight_scaled @ hessian_scaled

        # Time only the factorization, after the Hessian cast and earlier
        # work on this worker's stream have completed. CUDA/HIP timing uses
        # stream-ordered events so it adds no host synchronization.
        hessian64 = hessian_scaled.to(torch.float64)
        del hessian_scaled
        timing = _EighTiming(cuda=hessian64.is_cuda)
        try:
            eigenvalues64, eigenvectors64 = linalg_dispatch("eigh", hessian64)
        except torch._C._LinAlgError as exc:
            raise _AdmmNumericalFailure("eigh_failure", str(exc), iterations=0) from exc
        finally:
            timing.stop()
            eigh_durations.append(timing)
        del hessian64
        if not bool(torch.isfinite(eigenvalues64).all()):
            raise _AdmmNumericalFailure("non_finite_eigenvalues", iterations=0)
        # Select the adaptive penalty and the PairSwap gate from the float64
        # spectrum. Casting the eigenvalues to the working dtype first rounds
        # them, which can move the condition number across the 5e4/3e5
        # thresholds and change the schedule or PairSwap decision.
        eigenvalues64 = eigenvalues64.clamp_min(0)
        condition_number = self._condition_number(eigenvalues64)
        eigenvalues = eigenvalues64.to(weight.dtype)
        eigenvectors = eigenvectors64.to(weight.dtype)
        del eigenvalues64, eigenvectors64
        return column_sigma, weight_scaled, hessian_weight, eigenvalues, eigenvectors, condition_number

    def _admm_solve_with_norm(
        self,
        weight: torch.Tensor,
        hessian: torch.Tensor,
        mse_norm: float,
        prepare_system: Callable[[], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]],
    ) -> Tuple[torch.Tensor, List[_Grid], dict]:
        """Run Algorithm 1 from one fitted grid using the already-damped Hessian."""

        cfg = self.qcfg
        rows, columns = weight.shape
        dtype = weight.dtype
        column_sigma, weight_scaled, hessian_weight, eigenvalues, eigenvectors, condition_number = prepare_system()
        rho_initial, rho_update = admm_penalty_schedule(
            condition_number,
            float(cfg.rho),
            float(cfg.rho_update),
            enabled=bool(cfg.adaptive_penalty),
        )

        grids = self._fit_grids(weight, mse_norm=mse_norm)
        rtn = self._project(weight, grids)
        rtn_grids = grids
        initial_objective = self._objective(weight, rtn, hessian)

        discrete = rtn / column_sigma
        dual = torch.zeros_like(weight_scaled)
        previous = discrete.clone()
        denominator = discrete.square().sum().clamp_min(torch.finfo(dtype).tiny)

        chunk_rows = max(1, int(_WORK_CHUNK_BYTES // max(1, columns * weight.element_size())))
        # A non-finite iterate cannot recover, but scanning every iteration
        # would add a full-tensor reduction to the healthy path. Check on a
        # bounded cadence; the final objective check is the backstop for a
        # NaN introduced between checks.
        check_every = max(1, min(int(cfg.update_iter), 8))
        refresh_attempted = False
        refresh_accepted = False
        refresh_improvement = 0.0
        iterations = 0
        error_history: List[float] = []
        rho = rho_initial
        stop_reason = "max_iter"
        max_iter = int(cfg.max_iter)
        update_iter = int(cfg.update_iter)
        switch_iter = int(cfg.switch_iter)
        early_stop_tol = float(cfg.early_stop_tol)
        window = max(2, int(cfg.stagnation_window))
        finite_one = torch.ones((), dtype=dtype, device=weight.device)
        finite_zero = torch.zeros((), dtype=dtype, device=weight.device)
        # Reuse the fixed reference objective for stagnation and diagnostics.
        initial_objective_value = float(initial_objective.item())

        for step in range(max_iter):
            rho = admm_rho_at(step, rho_initial, rho_update, update_iter)
            right_hand_side = hessian_weight + rho * discrete - dual
            continuous = torch.empty_like(weight_scaled)
            check_iterate = step == 0 or (step + 1) % check_every == 0
            finite_iterate = None
            for start in range(0, rows, chunk_rows):
                end = min(start + chunk_rows, rows)
                block = right_hand_side[start:end] @ eigenvectors
                block = block / (eigenvalues + rho)
                block = block @ eigenvectors.t()
                if check_iterate:
                    block_finite = torch.isfinite(block).all()
                    finite_iterate = (
                        block_finite
                        if finite_iterate is None
                        else finite_iterate & block_finite
                    )
                continuous[start:end] = block
            del right_hand_side

            # The projection target is W + V / rho, not the continuous iterate.
            target_scaled = continuous + dual / rho
            target_weight = target_scaled * column_sigma
            projected = self._project(target_weight, grids)
            discrete = projected / column_sigma
            dual = dual + rho * (continuous - discrete)

            iterations = step + 1
            check_error = iterations % update_iter == 0
            # ``d_rel`` is non-negative, so a zero tolerance can never stop
            # early and does not need a per-iteration host read.
            check_stop = early_stop_tol > 0.0 and switch_iter <= iterations < max_iter

            # Stagnation is measured on the normalized reconstruction error,
            # not on the iterate change: a shrinking change is convergence,
            # while a flat error means the fixed grid has stopped helping.
            # Sample it once per penalty update to bound the extra matmul.
            current_error = self._objective(weight, projected, hessian) if check_error else None
            d_rel = (discrete - previous).square().sum() / denominator if check_stop else None

            # A non-finite iterate, the sampled objective and the early-stop
            # metric all live on the device. Read them together so an iteration
            # performs at most one device-to-host synchronization.
            reads: List[torch.Tensor] = []
            if finite_iterate is not None:
                reads.append(torch.where(finite_iterate, finite_one, finite_zero))
            if current_error is not None:
                reads.append(current_error)
            if d_rel is not None:
                reads.append(d_rel)
            values = torch.stack(reads).tolist() if reads else []
            read_index = 0
            if finite_iterate is not None:
                finite_ok = bool(values[read_index])
                read_index += 1
                if not finite_ok:
                    # A NaN/Inf iterate makes every later projection and the
                    # final objective meaningless. Stop here and use the RTN
                    # fallback instead of running the remaining iterations.
                    raise _AdmmNumericalFailure(
                        "non_finite_iterate",
                        f"iteration {iterations}",
                        iterations=iterations,
                        diagnostics={
                            "condition_number": condition_number,
                            "ill_conditioned": condition_number > ILL_CONDITIONED_THRESHOLD,
                            "rho_initial": rho_initial,
                            "rho_update": rho_update,
                            "rho_final": rho,
                            "refresh_attempts": int(refresh_attempted),
                            "refresh_attempted": refresh_attempted,
                            "refresh_accepted": refresh_accepted,
                            "refresh_improvement": refresh_improvement,
                            "initial_objective": initial_objective_value,
                            "grid_mse_norm": mse_norm,
                        },
                    )
            if check_error:
                current_error_value = values[read_index]
                read_index += 1
                error_rel = (
                    current_error_value / initial_objective_value
                    if initial_objective_value > 0.0
                    else current_error_value
                )
                error_history.append(error_rel)
            if check_stop:
                d_rel_value = values[read_index]
                read_index += 1

            if (
                cfg.refresh_on_stagnation
                and not refresh_attempted
                and len(error_history) >= window
            ):
                window_values = error_history[-window:]
                first_error = abs(window_values[0])
                spread = window_values[0] - min(window_values)
                flat = first_error == 0.0 or spread / first_error < float(cfg.stagnation_tol)
                if flat:
                    refresh_attempted = True
                    continuous_weight = continuous * column_sigma
                    refreshed = self._fit_grids(continuous_weight, mse_norm=mse_norm)
                    refreshed_projection = self._project(target_weight, refreshed)
                    refreshed_discrete = refreshed_projection / column_sigma
                    refresh_reads = [
                        projection_objective(target_scaled, discrete),
                        projection_objective(target_scaled, refreshed_discrete),
                    ]
                    if check_stop:
                        refresh_reads.append(
                            (refreshed_discrete - previous).square().sum() / denominator
                        )
                    refresh_values = torch.stack(refresh_reads).tolist()
                    old_value, new_value = refresh_values[0], refresh_values[1]
                    if refresh_accepts(new_value, old_value, float(cfg.refresh_accept_rel)):
                        refresh_accepted = True
                        refresh_improvement = 0.0 if old_value == 0.0 else (old_value - new_value) / old_value
                        dual = dual + rho * (discrete - refreshed_discrete)
                        discrete = refreshed_discrete
                        grids = refreshed
                        if check_stop:
                            d_rel_value = refresh_values[2]

            # Measure convergence on the iterate that will carry into the
            # next solve, including any accepted grid refresh.
            if check_stop and d_rel_value < early_stop_tol:
                stop_reason = "early_stop"
                break
            previous = discrete

        quantized = discrete * column_sigma
        # Land exactly on the final grid so packing recovers integer codes.
        quantized = self._project(quantized, grids)

        pairswap_ran = self._should_pairswap(condition_number)
        if pairswap_ran:
            quantized, flips = self._pairswap(weight, quantized, hessian, grids)
        else:
            flips = 0

        final_objective = self._objective(weight, quantized, hessian)
        final_value = float(final_objective.item())
        final_finite = math.isfinite(final_value)
        fallback_to_rtn = False
        fallback_reason: Optional[str] = None
        if not final_finite or final_value > initial_objective_value:
            fallback_reason = "non_finite_objective" if not final_finite else "worse_than_rtn"
            log.warn(
                "ADMM-Q: module `%s` start with mse=%s did not improve on its RTN initialization "
                "(initial=%s final=%s); using its RTN projection as the candidate.",
                self.name,
                mse_norm,
                initial_objective_value,
                final_value if final_finite else "nan",
            )
            quantized = rtn
            grids = rtn_grids
            final_value = initial_objective_value
            flips = 0
            fallback_to_rtn = True

        diagnostics = {
            "status": "solved",
            "converged": stop_reason == "early_stop",
            "stop_reason": stop_reason,
            "iterations": iterations,
            "max_iter": max_iter,
            "condition_number": condition_number,
            "ill_conditioned": condition_number > ILL_CONDITIONED_THRESHOLD,
            "rho_initial": rho_initial,
            "rho_update": rho_update,
            "rho_final": rho,
            "refresh_attempts": 1 if refresh_attempted else 0,
            "refresh_attempted": refresh_attempted,
            "refresh_accepted": refresh_accepted,
            "refresh_improvement": refresh_improvement,
            "pairswap_ran": pairswap_ran,
            "pairswap_flips": flips,
            "fallback_to_rtn": fallback_to_rtn,
            "fallback_strategy": FallbackStrategy.RTN.value if fallback_to_rtn else None,
            "fallback_reason": fallback_reason,
            "initial_objective": initial_objective_value,
            "final_objective": final_value,
            "grid_mse_norm": mse_norm,
        }
        if not math.isfinite(final_value):
            diagnostics.update(converged=False, stop_reason="fallback", fallback_reason="non_finite_loss")
            raise _AdmmNumericalFailure(
                "non_finite_loss",
                iterations=iterations,
                diagnostics=diagnostics,
            )
        return quantized, grids, diagnostics

    def _solve_device(self, source_device: torch.device) -> torch.device:
        """Return the device that runs one layer's ADMM-Q solve.

        The solve factorizes the preconditioned Hessian with
        ``torch.linalg.eigh`` in float64. The host and the CUDA namespace
        (NVIDIA CUDA and HIP) provide it; MPS has neither float64 nor ``eigh``,
        and XPU/NPU are not qualified for that factorization, so those layers
        run the solve on the host.
        """

        if source_device.type in _SOLVE_DEVICE_TYPES:
            return source_device
        return torch.device("cpu")

    def _set_skipped_diagnostics(self, reason: str) -> None:
        """Record a module that did not run the ADMM solve."""

        self.admmq_diagnostics = {
            "status": "skipped",
            "reason": reason,
            "converged": False,
            "stop_reason": "skipped",
            "iterations": 0,
            "max_iter": int(self.qcfg.max_iter),
            "condition_number": None,
            "eigh_seconds": None,
            "rho_final": None,
            "refresh_attempts": 0,
            "refresh_attempted": False,
            "refresh_accepted": False,
            "refresh_improvement": 0.0,
            "pairswap_ran": False,
            "pairswap_flips": 0,
            "fallback_to_rtn": False,
            "fallback_strategy": None,
            "fallback_reason": reason if reason == "insufficient_calibration" else None,
            "initial_objective": None,
            "final_objective": None,
            "grid_mse_norm": None,
            "grid_candidates": [],
            "grid_selection_gain": 0.0,
        }

    def _fallback_quantize(
        self,
        strategy: FallbackStrategy,
        blocksize: int,
        target_device: Optional[torch.device] = None,
        hessian_diag: Optional[torch.Tensor] = None,
    ):
        result = super()._fallback_quantize(
            strategy, blocksize, target_device=target_device, hessian_diag=hessian_diag
        )
        diagnostics = self.admmq_diagnostics
        if diagnostics is not None:
            diagnostics["fallback_to_rtn"] = strategy is FallbackStrategy.RTN
            diagnostics["fallback_strategy"] = strategy.value
        return result

    # ------------------------------------------------------------------
    # GPTQ entry point
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _quantize_impl(self, blocksize: int = 128):
        if isinstance(self.module, nn.Embedding):
            # The embedding Hessian is a token-frequency diagonal; the ADMM
            # split has nothing to gain over the exact per-group RTN projection.
            self._set_skipped_diagnostics("embedding")
            return self._quantize_embedding(blocksize=blocksize)

        from ..utils.fallback import should_use_fallback

        if self.nsamples == 0 or should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        ):
            # GPTQ selects the fallback strategy from the calibration coverage.
            self._set_skipped_diagnostics("insufficient_calibration")
            return super()._quantize_impl(blocksize=blocksize)

        start = time.time()
        target_device = getattr(self.module, "target_device", None)
        result_device = torch.device(self.module.weight.data.device)
        self.finalize_hessian(target_device=target_device)
        self._release_deferred_hessian_sources()
        if self.H is None:
            raise RuntimeError(f"ADMM-Q: module `{self.name}` has no captured Hessian.")

        source_device = self.H.device
        solve_device = self._solve_device(source_device)
        module_copy = self.module_copy
        self.module_copy = None
        inverse_permutation = None
        original_diagonal = None
        # Count factorization time across grid starts and any CPU retry.
        eigh_durations: List[_EighTiming] = []

        def solve():
            nonlocal inverse_permutation, original_diagonal
            # Each attempt owns its diagnostics, including the CPU retry.
            self.admmq_diagnostics = None
            hessian = self.H
            if hessian.device.type == "cuda":
                # Only the diagonal is changed by dead-column handling and
                # damping. Save it once so an allocation retry starts undamped.
                original_diagonal = hessian.diagonal().clone()
            weight = (
                self.clone_module(device=hessian.device)
                if module_copy is None
                else safe_move_to(module_copy, hessian.device, copy=True)
            )
            _neutralize_dead_columns(hessian, weight)
            if self.qcfg.desc_act:
                permutation = torch.argsort(hessian.diagonal(), descending=True, stable=True)
                hessian = hessian[permutation[:, None], permutation]
                weight = weight[:, permutation]
                inverse_permutation = torch.argsort(permutation, stable=True)

            # Replay inputs may use a model autocast policy, but the ADMM
            # iterates and the objective used to select codes require FP32.
            with torch.autocast(device_type=hessian.device.type, enabled=False):
                quantized, grids = self._admm_weight_solve(weight, hessian, eigh_durations=eigh_durations)
                loss = self._objective(weight, quantized, hessian) / max(1, self.nsamples)
            loss_value = float(loss.item())
            if not math.isfinite(loss_value):
                iterations = (
                    None
                    if self.admmq_diagnostics is None
                    else self.admmq_diagnostics.get("iterations")
                )
                raise _AdmmNumericalFailure(
                    "non_finite_loss",
                    f"module `{self.name}` produced a non-finite reconstruction loss",
                    iterations=iterations,
                )
            return quantized, grids, loss_value

        def prepare_cpu(device):
            self.H = safe_move_to(self.H, device)
            if original_diagonal is not None:
                self.H.diagonal().copy_(original_diagonal)

        try:
            if solve_device != source_device:
                log.warn(
                    "Quantization: Module `%s` -> ADMM-Q factorizes the Hessian with a "
                    "float64 eigendecomposition that is not qualified on `%s`; running "
                    "the solve on CPU. Due to this fallback, the calculation may take "
                    "much longer than normal.",
                    self.name,
                    source_device,
                )
                self.H = safe_move_to(self.H, solve_device)
                source_device = solve_device
            try:
                (quantized, grids, avg_loss), _ = self._run_with_accelerator_oom_cpu_fallback(
                    solve, source_device=source_device, stage="ADMM-Q solve", prepare_cpu=prepare_cpu
                )
            except (_AdmmNumericalFailure, torch._C._LinAlgError) as exc:
                # A failed factorization, a non-finite iterate or a non-finite
                # reconstruction loss is a property of this layer's Hessian or
                # weights. Keep the GPTQ family's RTN quantization for the
                # layer instead of aborting the whole model.
                reason = exc.reason if isinstance(exc, _AdmmNumericalFailure) else "eigh_failure"
                log.warn(
                    "ADMM-Q: module `%s` -> %s; using the GPTQ RTN fallback instead of aborting.",
                    self.name,
                    exc,
                )
                if self.admmq_diagnostics is None:
                    self.admmq_diagnostics = {
                        "status": "solved",
                        "converged": False,
                        "stop_reason": "fallback",
                        "iterations": (
                            exc.iterations if isinstance(exc, _AdmmNumericalFailure) else None
                        ),
                        "max_iter": int(self.qcfg.max_iter),
                        "condition_number": None,
                        "rho_final": None,
                        "refresh_attempts": 0,
                        "refresh_attempted": False,
                        "refresh_accepted": False,
                        "refresh_improvement": None,
                        "pairswap_ran": False,
                        "pairswap_flips": 0,
                        "fallback_reason": reason,
                        "initial_objective": None,
                        "final_objective": None,
                        "grid_mse_norm": None,
                        "grid_candidates": [],
                        "grid_selection_gain": 0.0,
                    }
                    if isinstance(exc, _AdmmNumericalFailure) and exc.diagnostics is not None:
                        self.admmq_diagnostics.update(exc.diagnostics)
                else:
                    self.admmq_diagnostics["fallback_reason"] = reason
                    self.admmq_diagnostics["converged"] = False
                    self.admmq_diagnostics["stop_reason"] = "fallback"
                self.admmq_diagnostics["eigh_seconds"] = _eigh_seconds(eigh_durations) if eigh_durations else None
                result = self._rtn_fallback_after_hessian_failure(blocksize)
                if not bool(torch.isfinite(result[0]).all()):
                    raise ValueError(
                        f"ADMM-Q: module `{self.name}` -> the RTN fallback also produced "
                        "non-finite weights; the captured Hessian or source weights are not finite."
                    ) from exc
                return result
        finally:
            self.H = None

        if inverse_permutation is not None:
            quantized = quantized[:, inverse_permutation]

        if self._tp_pad_cols:
            quantized = quantized[:, : self._original_columns]

        quantized = self._narrow_reconstruction(quantized)

        scale = torch.cat([grid.scale for grid in grids], dim=1)
        zero = torch.cat([grid.zero for grid in grids], dim=1)
        effective_group = self.columns if int(self.qcfg.group_size) <= 0 else int(self.qcfg.group_size)
        g_idx = torch.arange(self.columns, dtype=torch.int32, device=quantized.device) // effective_group
        if inverse_permutation is not None:
            g_idx = g_idx[inverse_permutation]
        if self._tp_pad_cols:
            g_idx = g_idx[: self._original_columns]
            scale = self.truncate_last_dim(scale, self._original_columns)
            zero = self.truncate_last_dim(zero, self._original_columns)

        scale, zero = self._sanitize_scale_and_log(scale, zero)

        quantized = safe_move_to(quantized, result_device)
        return (
            quantized,
            scale,
            zero,
            g_idx,
            time.time() - start,
            avg_loss,
            float(self.qcfg.damp_percent),
            self.nsamples,
        )


__all__ = [
    "ADMMQ",
    "ILL_CONDITIONED_RHO",
    "ILL_CONDITIONED_RHO_UPDATE",
    "ILL_CONDITIONED_SEVERE_RHO",
    "ILL_CONDITIONED_SEVERE_THRESHOLD",
    "ILL_CONDITIONED_THRESHOLD",
    "admm_penalty_schedule",
    "admm_rho_at",
    "pairswap_delta",
    "projection_objective",
    "refresh_accepts",
]
