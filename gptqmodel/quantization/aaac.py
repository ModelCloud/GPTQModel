# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room AAAC activation-aware dual-codebook weight quantizer.

The solver follows the published alternating assignment / codebook update
scheme.  Scale bytes, selection bits, code indices and BF16 codebooks are
stored through :mod:`gptqmodel.quantization.aaac_codec`.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import Conv1D

from ..looper.named_module import NamedModule
from ..utils.logger import setup_logger
from . import aaac_codec as codec
from .device_order import device_reduction_key as _device_reduction_key


log = setup_logger()

# Bound per-chunk working memory in elements (FP64 values are 8 bytes each).
_ROW_CHUNK_ELEMENTS = 2_000_000


@dataclass
class AAACQuantResult:
    """Packed AAAC payload plus its reconstructed weight."""

    indices: torch.Tensor
    scales: torch.Tensor
    tables: torch.Tensor
    selection: torch.Tensor
    quantized_weight: torch.Tensor
    in_features: int
    out_features: int
    bits: int
    group_size: int
    selection_group_size: int
    scale_type: str
    layout_version: str
    skipped: bool = False
    stats: Dict[str, Any] = field(default_factory=dict)


def _validate_solve_inputs(
    weight: torch.Tensor,
    importance: torch.Tensor,
    group_size: int,
    selection_group_size: int,
    outer_iters: int,
    inner_iters: int,
) -> Tuple[int, int, int]:
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("AAAC weight must be a 2-D tensor.")
    if not isinstance(importance, torch.Tensor) or importance.ndim != 1:
        raise ValueError("AAAC importance must be a 1-D tensor.")
    if weight.numel() == 0:
        raise ValueError("AAAC weight must be non-empty.")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    if int(importance.shape[0]) != in_features:
        raise ValueError(
            f"AAAC importance has {importance.shape[0]} entries, expected {in_features}."
        )
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("AAAC weight contains non-finite values.")
    imp = importance.to(dtype=torch.float64)
    if not bool(torch.isfinite(imp).all()):
        raise ValueError("AAAC importance contains non-finite values.")
    if bool((imp < 0).any()):
        raise ValueError("AAAC importance must be non-negative.")
    if int(group_size) not in codec.AAAC_GROUP_SIZES:
        raise ValueError(
            f"AAAC group_size must be one of {codec.AAAC_GROUP_SIZES}, got {group_size}."
        )
    codec.scale_type_for_group_size(int(group_size))
    codec.validate_selection_group_size(int(selection_group_size), int(group_size))
    if int(outer_iters) <= 0:
        raise ValueError("AAAC outer_iters must be positive.")
    if int(inner_iters) <= 0:
        raise ValueError("AAAC inner_iters must be positive.")
    return out_features, in_features, int(group_size)


def _quantile(sorted_values: torch.Tensor, q: float) -> torch.Tensor:
    length = int(sorted_values.numel())
    if length == 1:
        return sorted_values[0].clone()
    position = float(q) * float(length - 1)
    lo = int(torch.floor(torch.tensor(position)).item())
    hi = int(torch.ceil(torch.tensor(position)).item())
    lo = max(0, min(lo, length - 1))
    hi = max(0, min(hi, length - 1))
    if lo == hi:
        return sorted_values[lo].clone()
    frac = position - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _initial_tables(normalized: torch.Tensor) -> torch.Tensor:
    sorted_values, _ = torch.sort(normalized.reshape(-1), stable=True)
    rows = []
    for table_index in range(2):
        entries = []
        for index in range(codec.AAAC_TABLE_SIZE):
            if table_index == 0:
                q = index / float(codec.AAAC_TABLE_SIZE - 1)
            else:
                q = 1.0 / 30.0 + 29.0 * index / 450.0
            entries.append(_quantile(sorted_values, q))
        rows.append(torch.stack(entries))
    return torch.stack(rows)


def _nearest_codes(values: torch.Tensor, table: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Nearest entry indices and squared distances with lowest-index tie breaking."""

    best = torch.full_like(values, float("inf"))
    codes = torch.zeros(values.shape, dtype=torch.int64, device=values.device)
    for index in range(codec.AAAC_TABLE_SIZE):
        diff = values - table[index]
        dist_sq = diff * diff
        better = dist_sq < best
        best = torch.where(better, dist_sq, best)
        codes = torch.where(better, index, codes)
    return codes, best


def _assign(
    tables: torch.Tensor,
    normalized: torch.Tensor,
    column_weight: torch.Tensor,
    selection_group_size: int,
    *,
    return_codes: bool = False,
) -> Tuple[torch.Tensor, float, Optional[torch.Tensor]]:
    """Choose one of the two tables per selection group and nearest entry."""

    rows, padded = normalized.shape
    groups = padded // selection_group_size
    col_groups = torch.arange(padded, device=normalized.device) // selection_group_size
    chunk_rows = max(1, min(rows, _ROW_CHUNK_ELEMENTS // max(1, padded)))
    sigma = torch.zeros((rows, groups), dtype=torch.bool, device=normalized.device)
    codes_all = (
        torch.zeros((rows, padded), dtype=torch.int64, device=normalized.device)
        if return_codes
        else None
    )
    total = torch.zeros((), dtype=torch.float64, device=normalized.device)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        values = normalized[start:stop]
        code0, dist0 = _nearest_codes(values, tables[0])
        code1, dist1 = _nearest_codes(values, tables[1])
        weighted0 = dist0 * column_weight.unsqueeze(0)
        weighted1 = dist1 * column_weight.unsqueeze(0)
        err0 = weighted0.reshape(stop - start, groups, selection_group_size).sum(dim=-1)
        err1 = weighted1.reshape(stop - start, groups, selection_group_size).sum(dim=-1)
        chosen = err1 < err0
        sigma[start:stop] = chosen
        chosen_cols = chosen[:, col_groups]
        selected = torch.where(chosen_cols, dist1, dist0)
        total = total + (selected * column_weight.unsqueeze(0)).sum()
        if codes_all is not None:
            codes_all[start:stop] = torch.where(chosen_cols, code1, code0)
    return sigma, float(total.item()), codes_all


def _update_tables(
    tables: torch.Tensor,
    sigma: torch.Tensor,
    normalized: torch.Tensor,
    column_weight: torch.Tensor,
    selection_group_size: int,
    inner_iters: int,
) -> torch.Tensor:
    rows, padded = normalized.shape
    col_groups = torch.arange(padded, device=normalized.device) // selection_group_size
    chunk_rows = max(1, min(rows, _ROW_CHUNK_ELEMENTS // max(1, padded)))
    updated = tables.clone()
    for table_index in range(2):
        current = tables[table_index].clone()
        for _ in range(inner_iters):
            sum_weights = torch.zeros(
                codec.AAAC_TABLE_SIZE, dtype=torch.float64, device=normalized.device
            )
            sum_weighted = torch.zeros(
                codec.AAAC_TABLE_SIZE, dtype=torch.float64, device=normalized.device
            )
            for start in range(0, rows, chunk_rows):
                stop = min(start + chunk_rows, rows)
                values = normalized[start:stop]
                assigned = sigma[start:stop][:, col_groups] == bool(table_index)
                mask = assigned & (column_weight.unsqueeze(0) > 0)
                if not bool(mask.any()):
                    continue
                points = values[mask]
                weights = column_weight.unsqueeze(0).expand_as(values)[mask]
                point_codes, _ = _nearest_codes(points, current)
                sum_weights.scatter_add_(0, point_codes, weights)
                sum_weighted.scatter_add_(0, point_codes, weights * points)
            nonempty = sum_weights > 0
            next_table = current.clone()
            next_table[nonempty] = sum_weighted[nonempty] / sum_weights[nonempty]
            current = next_table
        current = torch.sort(current, stable=True).values
        updated[table_index] = current
    return updated


def _packed_selection(sigma: torch.Tensor, group_size: int, selection_group_size: int) -> torch.Tensor:
    if selection_group_size == group_size:
        return torch.empty((0,), dtype=torch.uint8, device=sigma.device)
    return codec.pack_selection(sigma)


def _skipped_result(
    weight: torch.Tensor,
    importance: torch.Tensor,
    group_size: int,
    selection_group_size: int,
    reason: str,
) -> AAACQuantResult:
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    padded = codec.padded_in_features(in_features, group_size)
    scale_bytes, _ = codec.encode_scales(weight, group_size, selection_group_size)
    indices = torch.zeros(
        (out_features, padded // 2), dtype=torch.uint8, device=weight.device
    )
    tables = torch.zeros((2, codec.AAAC_TABLE_SIZE), dtype=torch.bfloat16, device=weight.device)
    selection_groups = padded // selection_group_size
    if selection_group_size < group_size:
        sigma = torch.zeros(
            (out_features, selection_groups), dtype=torch.bool, device=weight.device
        )
        selection = codec.pack_selection(sigma)
    else:
        selection = torch.empty((0,), dtype=torch.uint8, device=weight.device)
    quantized = torch.zeros(
        (out_features, in_features), dtype=torch.float32, device=weight.device
    )
    stats: Dict[str, Any] = {
        "objective": 0.0,
        "objective_history": [],
        "skip_reason": reason,
        "skipped": True,
    }
    return AAACQuantResult(
        indices=indices,
        scales=scale_bytes,
        tables=tables,
        selection=selection,
        quantized_weight=quantized,
        in_features=in_features,
        out_features=out_features,
        bits=codec.AAAC_BITS,
        group_size=int(group_size),
        selection_group_size=int(selection_group_size),
        scale_type=codec.scale_type_for_group_size(int(group_size)),
        layout_version=codec.AAAC_LAYOUT_VERSION,
        skipped=True,
        stats=stats,
    )


def aaac_objective(
    weight: torch.Tensor,
    importance: torch.Tensor,
    indices: torch.Tensor,
    scales: torch.Tensor,
    tables: torch.Tensor,
    selection: Optional[torch.Tensor],
    *,
    group_size: int,
    selection_group_size: int,
) -> float:
    """Return the activation-weighted diagonal objective of a packed payload."""

    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("AAAC objective weight must be a 2-D tensor.")
    if not isinstance(importance, torch.Tensor) or importance.ndim != 1:
        raise ValueError("AAAC objective importance must be a 1-D tensor.")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    if int(importance.shape[0]) != in_features:
        raise ValueError("AAAC objective importance does not match weight columns.")
    if int(group_size) == int(selection_group_size):
        selection_arg = None
    else:
        selection_arg = selection
    decoded = codec.decode_weight(
        indices,
        scales,
        tables,
        selection_arg,
        out_features=out_features,
        in_features=in_features,
        group_size=int(group_size),
        selection_group_size=int(selection_group_size),
    )
    diff = decoded.to(torch.float64) - weight.to(torch.float64)
    weighted = diff * diff * importance.to(device=diff.device, dtype=torch.float64).unsqueeze(0)
    return float(weighted.sum().item())


def aaac_solve(
    weight: torch.Tensor,
    importance: torch.Tensor,
    *,
    group_size: int = 128,
    selection_group_size: int = 16,
    outer_iters: int = 3,
    inner_iters: int = 10,
) -> AAACQuantResult:
    """Quantize a ``[out, in]`` weight matrix against per-column importance."""

    out_features, in_features, group_size = _validate_solve_inputs(
        weight,
        importance,
        group_size,
        selection_group_size,
        outer_iters,
        inner_iters,
    )
    selection_group_size = int(selection_group_size)
    outer_iters = int(outer_iters)
    inner_iters = int(inner_iters)
    device = weight.device
    imp = importance.to(device=device, dtype=torch.float64)
    if not bool((imp > 0).any()):
        return _skipped_result(weight, imp, group_size, selection_group_size, "zero_importance")

    padded = codec.padded_in_features(in_features, group_size)
    scale_bytes, scale_values = codec.encode_scales(
        weight, group_size, selection_group_size
    )
    scales_positive = scale_values.to(device=device, dtype=torch.float64)
    column_groups = torch.arange(in_features, device=device) // group_size
    normalized = torch.zeros(
        (out_features, padded), dtype=torch.float64, device=device
    )
    weight_f64 = weight.detach().to(device=device, dtype=torch.float64)
    chunk_rows = max(1, min(out_features, _ROW_CHUNK_ELEMENTS // max(1, in_features)))
    for start in range(0, out_features, chunk_rows):
        stop = min(start + chunk_rows, out_features)
        normalized[start:stop, :in_features] = (
            weight_f64[start:stop] / scales_positive[start:stop][:, column_groups]
        )
    column_weight = torch.zeros(padded, dtype=torch.float64, device=device)
    column_weight[:in_features] = imp

    tables = _initial_tables(normalized[:, :in_features])
    objective_history: List[float] = []

    sigma, objective, _ = _assign(
        tables, normalized, column_weight, selection_group_size
    )
    objective_history.append(objective)
    for _ in range(outer_iters):
        tables = _update_tables(
            tables, sigma, normalized, column_weight, selection_group_size, inner_iters
        )
        sigma, objective, _ = _assign(
            tables, normalized, column_weight, selection_group_size
        )
        objective_history.append(objective)

    # Round the final codebooks to BF16 and redo selection and codes from scratch.
    encoded_tables = codec.encode_tables(tables)
    rounded_tables = codec.decode_tables(encoded_tables).to(device=device, dtype=torch.float64)
    sigma, _, codes = _assign(
        rounded_tables,
        normalized,
        column_weight,
        selection_group_size,
        return_codes=True,
    )
    assert codes is not None
    codes[:, in_features:] = 0
    if selection_group_size == group_size:
        scale_bytes, _ = codec.encode_scales(
            weight, group_size, selection_group_size, selection=sigma
        )
    selection = _packed_selection(sigma, group_size, selection_group_size)
    indices = codec.pack_indices(codes)
    decoded = codec.decode_weight(
        indices,
        scale_bytes,
        encoded_tables,
        None if selection_group_size == group_size else selection,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        selection_group_size=selection_group_size,
    )
    objective = aaac_objective(
        weight,
        importance,
        indices,
        scale_bytes,
        encoded_tables,
        selection,
        group_size=group_size,
        selection_group_size=selection_group_size,
    )
    stats: Dict[str, Any] = {
        "objective": float(objective),
        "objective_history": [float(value) for value in objective_history],
        "skipped": False,
    }
    return AAACQuantResult(
        indices=indices,
        scales=scale_bytes,
        tables=encoded_tables,
        selection=selection,
        quantized_weight=decoded,
        in_features=in_features,
        out_features=out_features,
        bits=codec.AAAC_BITS,
        group_size=group_size,
        selection_group_size=selection_group_size,
        scale_type=codec.scale_type_for_group_size(group_size),
        layout_version=codec.AAAC_LAYOUT_VERSION,
        skipped=False,
        stats=stats,
    )


class AAAC:
    """AAAC quantizer task for one ``nn.Linear`` / ``Conv1D`` layer."""

    needs_module_output = False

    def __init__(self, module: nn.Module, qcfg: Optional[Any] = None):
        if qcfg is None:
            from .config import AAACConfig

            qcfg = AAACConfig()
        self.qcfg = qcfg
        if isinstance(module, NamedModule):
            self.module = module.module
            self.name = module.name
        else:
            self.module = module
            self.name = getattr(module, "name", module.__class__.__name__)
        self._validate_module(self.module)
        weight = self.module.weight
        if isinstance(self.module, Conv1D):
            self.rows, self.columns = int(weight.shape[1]), int(weight.shape[0])
        else:
            self.rows, self.columns = int(weight.shape[0]), int(weight.shape[1])
        self.dev = weight.device
        self.nsamples = 0
        self.fwd_counter = 0
        self.lock = threading.Lock()
        self._importance_chunks: Dict[torch.device, torch.Tensor] = {}
        self.expected_nsamples: Optional[float] = None
        self.fallback_used = False
        self.quant_result: Optional[AAACQuantResult] = None

    @staticmethod
    def _validate_module(module: nn.Module) -> None:
        if not isinstance(module, (nn.Linear, Conv1D)):
            raise ValueError(
                "AAAC supports only `nn.Linear` and `gptqmodel_torch.conv1d.Conv1D` layers, got "
                f"`{module.__class__.__name__}`."
            )

    def free(self) -> None:
        with self.lock:
            self._importance_chunks.clear()

    @property
    def importance(self) -> torch.Tensor:
        with self.lock:
            chunks = [
                (device, tensor)
                for device, tensor in self._importance_chunks.items()
            ]
        total = torch.zeros(
            (self.columns,), dtype=torch.float64, device=self.dev
        )
        for device, chunk in sorted(chunks, key=lambda item: _device_reduction_key(item[0])):
            total.add_(chunk.to(device=self.dev, dtype=torch.float64))
        return total

    @torch.no_grad()
    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ) -> None:
        del out, batch_index
        if not isinstance(inp, torch.Tensor) or inp.dim() == 0:
            raise ValueError("AAAC.add_batch expects an input with at least one dimension.")
        if int(inp.shape[-1]) != self.columns:
            raise ValueError(
                f"AAAC.add_batch expected {self.columns} input features, got {inp.shape[-1]}."
            )
        if not bool(torch.isfinite(inp).all()):
            raise ValueError("AAAC.add_batch input contains non-finite values.")
        rows = inp.reshape(-1, self.columns).to(torch.float64)
        if row_weights is not None:
            if not isinstance(row_weights, torch.Tensor):
                raise ValueError("AAAC.add_batch row_weights must be a tensor.")
            weights = row_weights.reshape(-1).to(device=rows.device, dtype=torch.float64)
            if int(weights.numel()) != int(rows.shape[0]):
                raise ValueError(
                    f"AAAC.add_batch row_weights has {weights.numel()} entries, expected {rows.shape[0]}."
                )
            if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
                raise ValueError("AAAC.add_batch row_weights must be finite and non-negative.")
            squared = rows * rows * weights.unsqueeze(1)
        else:
            squared = rows * rows
        contribution = squared.sum(dim=0)
        if not bool(torch.isfinite(contribution).all()):
            raise ValueError("AAAC.add_batch accumulated non-finite importance.")
        device = inp.device
        with self.lock:
            self.fwd_counter += 1
            chunk = self._importance_chunks.get(device)
            if chunk is None:
                chunk = torch.zeros(
                    (self.columns,), dtype=torch.float64, device=device
                )
                self._importance_chunks[device] = chunk
            chunk.add_(contribution.to(device=device))
            self.nsamples += int(rows.shape[0])

    def _layer_weight(self) -> torch.Tensor:
        weight = self.module.weight.detach()
        if isinstance(self.module, Conv1D):
            weight = weight.t()
        return weight

    @torch.no_grad()
    def quantize(self) -> Tuple[AAACQuantResult, float, float]:
        start = time.time()
        weight = self._layer_weight().to(device=self.dev)
        importance = self.importance.to(device=weight.device)
        group_size = int(getattr(self.qcfg, "group_size", 128))
        selection_group_size = int(getattr(self.qcfg, "selection_group_size", 16))
        outer_iters = int(getattr(self.qcfg, "outer_iters", 3))
        inner_iters = int(getattr(self.qcfg, "inner_iters", 10))
        if self.nsamples == 0:
            result = aaac_solve(
                weight,
                torch.zeros_like(importance),
                group_size=group_size,
                selection_group_size=selection_group_size,
                outer_iters=outer_iters,
                inner_iters=inner_iters,
            )
            result.stats["skip_reason"] = "no_calibration_samples"
        else:
            result = aaac_solve(
                weight,
                importance,
                group_size=group_size,
                selection_group_size=selection_group_size,
                outer_iters=outer_iters,
                inner_iters=inner_iters,
            )
        duration = time.time() - start
        loss = float(result.stats.get("objective", 0.0))
        result.stats["loss"] = loss
        result.stats["nsamples"] = int(self.nsamples)
        result.stats["duration"] = float(duration)
        self.quant_result = result
        return result, duration, loss
