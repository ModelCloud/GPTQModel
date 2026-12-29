# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""EXL3 solver settings, and choosing between them on held-out calibration data.

The settings types carry EXL3's released constants as defaults, so a config that
does not name a solver quantizes exactly as before.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from itertools import product
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch


def _finite(owner: str, name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{owner}: `{name}` must be a finite number, got {value!r}.")
    return float(value)


def _from_mapping(cls, value: Mapping, base: Any = None):
    """Build ``cls`` from a dict, or change only the named fields of ``base``."""

    known = {item.name for item in fields(cls)}
    unknown = sorted(set(value) - known)
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown setting(s) {unknown}; expected {sorted(known)}.")
    return replace(base, **value) if isinstance(base, cls) else cls(**value)


@dataclass(frozen=True)
class LDLQSolverConfig:
    """Settings of the solve that turns weights into EXL3 codes.

    ``damping`` is added to the calibration Hessian's diagonal as a fraction of
    its mean. More damping trusts a small calibration set less. ``seed`` picks
    the random signs EXL3 multiplies rows and columns by.
    """

    damping: float = 0.025
    seed: int = 787

    def __post_init__(self):
        damping = _finite("LDLQSolverConfig", "damping", self.damping)
        if damping <= 0.0:
            # The solve factors the damped Hessian, which is singular whenever
            # there are fewer calibration tokens than input columns.
            raise ValueError(f"LDLQSolverConfig: `damping` must be above 0, got {damping}.")
        object.__setattr__(self, "damping", damping)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"LDLQSolverConfig: `seed` must be a non-negative integer, got {self.seed!r}.")

    @classmethod
    def grid(cls, **values) -> "BestOf":
        """Return a :class:`BestOf` over every combination of the listed values.

        ``LDLQSolverConfig.grid(damping=(0.01, 0.025, 0.1))`` tries three
        settings per module.
        """

        unknown = sorted(set(values) - {item.name for item in fields(cls)})
        if unknown:
            raise ValueError(f"LDLQSolverConfig.grid: unknown setting(s) {unknown}.")
        axes = [tuple(value) if isinstance(value, (list, tuple)) else (value,) for value in values.values()]
        return BestOf(*(cls(**dict(zip(values, point))) for point in product(*axes)))

    def to_dict(self) -> Dict[str, Any]:
        return {"damping": self.damping, "seed": self.seed}


@dataclass(frozen=True)
class GoldenSectionScaleSolverConfig:
    """Range and precision of the search for each tensor's one global scale.

    The search narrows ``[low, high]`` until it is no wider than ``tol``. It
    assumes the error has one minimum in the range.
    """

    low: float = 0.1
    high: float = 1.9
    tol: float = 0.01

    def __post_init__(self):
        owner = "GoldenSectionScaleSolverConfig"
        for name in ("low", "high", "tol"):
            object.__setattr__(self, name, _finite(owner, name, getattr(self, name)))
        if not 0.0 < self.low < self.high:
            raise ValueError(f"{owner}: needs 0 < low < high, got low={self.low}, high={self.high}.")
        # Below this the interval stops shrinking in float64 and never ends.
        if not 1e-6 <= self.tol < self.high - self.low:
            raise ValueError(f"{owner}: `tol` must be at least 1e-6 and below high - low, got {self.tol}.")

    def to_dict(self) -> Dict[str, Any]:
        return {"low": self.low, "high": self.high, "tol": self.tol}


@dataclass(frozen=True)
class HeldOut:
    """Judge candidates on calibration batches they were not fitted on.

    Every ``round(1 / fraction)``-th batch is held out, so the same calibration
    set always splits the same way.
    """

    fraction: float = 0.2

    def __post_init__(self):
        fraction = _finite("HeldOut", "fraction", self.fraction)
        if not 0.0 < fraction <= 0.5:
            raise ValueError(f"HeldOut: `fraction` must be above 0 and at most 0.5, got {fraction}.")
        object.__setattr__(self, "fraction", fraction)

    @property
    def every(self) -> int:
        """One batch in this many is held out."""
        return max(2, round(1.0 / self.fraction))

    def holds_out(self, batch_index: int) -> bool:
        return batch_index % self.every == self.every - 1


@dataclass(frozen=True, init=False)
class BestOf:
    """Solve each module with every candidate and keep the one that generalizes.

    Each candidate is fitted without the held-out batches and scored on them.
    The winner is then solved again on all batches, so this costs one extra
    solve per candidate and a second Hessian per module. A tie keeps the
    candidate listed first.
    """

    candidates: Tuple[LDLQSolverConfig, ...]
    check: HeldOut

    def __init__(self, *candidates, check: Union[HeldOut, Mapping, None] = None):
        if len(candidates) < 2:
            raise ValueError("BestOf: list at least two candidates.")
        parsed = tuple(
            _from_mapping(LDLQSolverConfig, item) if isinstance(item, Mapping) else item for item in candidates
        )
        for item in parsed:
            if not isinstance(item, LDLQSolverConfig):
                raise ValueError(f"BestOf: candidates must be `LDLQSolverConfig`, got {type(item).__name__}.")
        if len(set(parsed)) != len(parsed):
            raise ValueError("BestOf: the same candidate is listed twice.")
        if check is None:
            check = HeldOut()
        elif isinstance(check, Mapping):
            check = _from_mapping(HeldOut, check)
        elif not isinstance(check, HeldOut):
            raise ValueError(f"BestOf: `check` must be a `HeldOut`, got {type(check).__name__}.")
        object.__setattr__(self, "candidates", parsed)
        object.__setattr__(self, "check", check)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidates": [item.to_dict() for item in self.candidates],
            "check": {"fraction": self.check.fraction},
        }


EXL3Solver = Union[LDLQSolverConfig, BestOf]

# Bound each FP64 scoring tile to 64 MiB so wide layers never materialize a
# full-size FP64 Hessian and weight-difference copy at once.
_HELD_OUT_TILE_ELEMENTS = 1 << 23
_HELD_OUT_MAX_COLUMNS = 1024


def _held_out_row_tile(hessian: torch.Tensor, start: int, end: int) -> torch.Tensor:
    return hessian[start:end, :].to(torch.float64)


def _held_out_column_tile(
    weight: torch.Tensor, quantized: torch.Tensor, device: torch.device, start: int, end: int
) -> torch.Tensor:
    weight_block = weight[:, start:end].to(device)
    quantized_block = quantized[:, start:end].to(device)
    difference = weight_block - quantized_block
    del weight_block, quantized_block
    return difference.to(torch.float64)


def _held_out_tile_contribution(
    hessian_tile: torch.Tensor, delta: torch.Tensor, row_start: int, row_end: int
) -> float:
    product = hessian_tile @ delta
    product.mul_(delta[row_start:row_end, :])
    return float(product.sum())


def normalize_exl3_solver(value: Any, base: Optional[EXL3Solver] = None) -> EXL3Solver:
    """Return a typed solver. A partial dict changes only those fields of ``base``."""

    if value is None:
        return base if base is not None else LDLQSolverConfig()
    if isinstance(value, (LDLQSolverConfig, BestOf)):
        return value
    if isinstance(value, Mapping):
        if "candidates" in value:
            unknown = sorted(set(value) - {"candidates", "check"})
            if unknown:
                raise ValueError(f"BestOf: unknown setting(s) {unknown}.")
            return BestOf(*value["candidates"], check=value.get("check"))
        return _from_mapping(LDLQSolverConfig, value, base)
    raise ValueError(
        f"EXL3Config: `solver` must be `LDLQSolverConfig`, `BestOf`, a dict, or None, got {type(value).__name__}."
    )


def normalize_exl3_scale_solver(
    value: Any, base: Optional[GoldenSectionScaleSolverConfig] = None
) -> GoldenSectionScaleSolverConfig:
    """Return a typed scale search. A partial dict changes only those fields of ``base``."""

    if value is None:
        return base if base is not None else GoldenSectionScaleSolverConfig()
    if isinstance(value, GoldenSectionScaleSolverConfig):
        return value
    if isinstance(value, Mapping):
        return _from_mapping(GoldenSectionScaleSolverConfig, value, base)
    raise ValueError(
        "EXL3Config: `scale_solver` must be `GoldenSectionScaleSolverConfig`, a dict, or None, "
        f"got {type(value).__name__}."
    )


@torch.no_grad()
def held_out_error(weight: torch.Tensor, quantized: torch.Tensor, hessian: torch.Tensor) -> float:
    """Return ``||X (W - Q)||^2`` for the inputs ``X`` with ``hessian = X^T X``.

    Both weights are ``(in_features, out_features)``. The Hessian must be the
    undamped held-out one: a candidate scored with its own damping would be
    judged by a different ruler than the others. Accumulated in FP64 because
    neighbouring candidates can differ by less than FP32 resolves.

    The quadratic form is accumulated in FP64. When the two FP64 operands do
    not fit in one 64 MiB tile each, Hessian rows and output columns are
    streamed in bounded tiles so no full-size FP64 Hessian or weight-difference
    copy is allocated.
    """

    if weight.ndim != 2 or quantized.shape != weight.shape:
        raise ValueError(
            f"held_out_error: weight and quantized must be equal 2-D tensors, "
            f"got {tuple(weight.shape)} and {tuple(quantized.shape)}."
        )
    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    if hessian.ndim != 2 or tuple(hessian.shape) != (rows, rows):
        raise ValueError(f"held_out_error: hessian must be ({rows}, {rows}), got {tuple(hessian.shape)}.")
    if rows == 0 or columns == 0:
        return 0.0

    device = hessian.device
    hessian_elements = rows * rows
    delta_elements = rows * columns
    if hessian_elements <= _HELD_OUT_TILE_ELEMENTS and delta_elements <= _HELD_OUT_TILE_ELEMENTS:
        # Both full FP64 operands already fit the tile budget: keep the
        # single-pass arithmetic for small layers.
        hessian64 = hessian.to(torch.float64)
        delta = (weight.to(device) - quantized.to(device)).to(torch.float64)
        total = 0.0
        # Slice the output columns so the FP64 product stays small on wide layers.
        for block in delta.split(_HELD_OUT_MAX_COLUMNS, dim=1):
            total += float(((hessian64 @ block) * block).sum())
        return total

    row_tile = max(1, min(rows, _HELD_OUT_TILE_ELEMENTS // rows))
    col_tile = max(1, min(columns, _HELD_OUT_MAX_COLUMNS, _HELD_OUT_TILE_ELEMENTS // rows))
    total = 0.0
    if rows <= columns:
        # Convert the smaller Hessian once; stream the wider weight columns.
        for row_start in range(0, rows, row_tile):
            row_end = min(row_start + row_tile, rows)
            hessian_tile = _held_out_row_tile(hessian, row_start, row_end)
            for column_start in range(0, columns, col_tile):
                column_end = min(column_start + col_tile, columns)
                delta = _held_out_column_tile(weight, quantized, device, column_start, column_end)
                total += _held_out_tile_contribution(hessian_tile, delta, row_start, row_end)
                del delta
            del hessian_tile
    else:
        # Convert the smaller weight difference once; stream the taller Hessian.
        for column_start in range(0, columns, col_tile):
            column_end = min(column_start + col_tile, columns)
            delta = _held_out_column_tile(weight, quantized, device, column_start, column_end)
            for row_start in range(0, rows, row_tile):
                row_end = min(row_start + row_tile, rows)
                hessian_tile = _held_out_row_tile(hessian, row_start, row_end)
                total += _held_out_tile_contribution(hessian_tile, delta, row_start, row_end)
                del hessian_tile
            del delta
    return total


@torch.no_grad()
def choose_exl3_solver(
    solver: BestOf,
    *,
    weight: torch.Tensor,
    total: torch.Tensor,
    held_out: torch.Tensor,
    solve: Callable[[LDLQSolverConfig, torch.Tensor], torch.Tensor],
) -> Tuple[LDLQSolverConfig, List[float]]:
    """Return the winning candidate and every candidate's held-out error.

    ``total`` and ``held_out`` are raw ``X^T X`` sums, so their difference is
    the Hessian of exactly the fitted batches. ``solve(candidate, hessian)``
    must return the decoded weight and may overwrite the Hessian it is given.
    """

    scores = []
    for candidate in solver.candidates:
        quantized = solve(candidate, total - held_out)
        score = held_out_error(weight, quantized, held_out)
        scores.append(score if math.isfinite(score) else math.inf)
    if not any(math.isfinite(score) for score in scores):
        raise RuntimeError("BestOf: no candidate produced a finite held-out error.")
    return solver.candidates[scores.index(min(scores))], scores


__all__ = [
    "BestOf",
    "GoldenSectionScaleSolverConfig",
    "HeldOut",
    "LDLQSolverConfig",
    "choose_exl3_solver",
    "held_out_error",
    "normalize_exl3_scale_solver",
    "normalize_exl3_solver",
]
