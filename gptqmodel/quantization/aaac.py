# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room AAAC activation-aware dual-codebook weight quantizer.

The solver follows the published alternating assignment / codebook update
scheme.  Scale bytes, selection bits, code indices and BF16 codebooks are
stored through :mod:`gptqmodel.quantization.aaac_codec`.
"""

from __future__ import annotations

import math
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
_OBJECTIVE_CHUNK_ELEMENTS = 500_000
_IMPORTANCE_CHUNK_ELEMENTS = 2_000_000
_SORT_CHUNK_ELEMENTS = 262_144
_HISTOGRAM_BINS = 16_384
_HISTOGRAM_COLLECT_LIMIT = 4_000_000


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
        raise ValueError(f"AAAC importance has {importance.shape[0]} entries, expected {in_features}.")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("AAAC weight contains non-finite values.")
    imp = importance.to(dtype=torch.float64)
    if not bool(torch.isfinite(imp).all()):
        raise ValueError("AAAC importance contains non-finite values.")
    if bool((imp < 0).any()):
        raise ValueError("AAAC importance must be non-negative.")
    codec.validate_selection_group_size(selection_group_size, group_size)
    for name, value in (("outer_iters", outer_iters), ("inner_iters", inner_iters)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"AAAC {name} must be a positive integer.")
    return out_features, in_features, group_size


def _quantile(sorted_values: torch.Tensor, q: float) -> torch.Tensor:
    length = int(sorted_values.numel())
    if length == 1:
        return sorted_values[0].clone()
    position = float(q) * float(length - 1)
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return sorted_values[lo].clone()
    frac = position - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _rank_requests(numel: int) -> List[Tuple[int, int, float]]:
    """Floor/ceil rank and interpolation fraction for each codebook quantile."""

    requests: List[Tuple[int, int, float]] = []
    for table_index in range(codec.AAAC_NUM_TABLES):
        for index in range(codec.AAAC_TABLE_SIZE):
            if table_index == 0:
                q = index / float(codec.AAAC_TABLE_SIZE - 1)
            else:
                q = 1.0 / 30.0 + 29.0 * index / 450.0
            position = float(q) * float(numel - 1)
            lo = math.floor(position)
            hi = math.ceil(position)
            requests.append((lo, hi, position - lo))
    return requests


class _NormalizedRows:
    """Lazily materialize bounded FP64 ``weight / scale`` row chunks."""

    def __init__(
        self,
        weight: torch.Tensor,
        scales_positive: torch.Tensor,
        in_features: int,
        padded: int,
        group_size: int,
    ) -> None:
        self.weight = weight
        self.scales_positive = scales_positive
        self.in_features = int(in_features)
        self.padded = int(padded)
        self.group_size = int(group_size)
        self.shape = (int(weight.shape[0]), self.padded)
        self.device = weight.device

    def chunk(self, start: int, stop: int) -> torch.Tensor:
        rows = stop - start
        chunk = torch.zeros((rows, self.padded), dtype=torch.float64, device=self.device)
        chunk[:, : self.in_features].copy_(self.weight[start:stop])
        chunk.view(rows, self.padded // self.group_size, self.group_size).div_(
            self.scales_positive[start:stop].unsqueeze(-1)
        )
        return chunk


class _TensorRows:
    """Expose an already-materialized normalized matrix through ``chunk``."""

    def __init__(self, values: torch.Tensor) -> None:
        self.values = values
        self.shape = values.shape
        self.device = values.device

    def chunk(self, start: int, stop: int) -> torch.Tensor:
        return self.values[start:stop]


def _rows_source(values) -> "_NormalizedRows | _TensorRows":
    if isinstance(values, (_NormalizedRows, _TensorRows)):
        return values
    return _TensorRows(values)


def _materialize_rows(source, width: int) -> torch.Tensor:
    if isinstance(source, _TensorRows):
        return source.values
    rows, cols = int(source.shape[0]), int(source.shape[1])
    out = torch.empty((rows, int(width)), dtype=torch.float64, device=source.device)
    chunk_rows = max(1, _ROW_CHUNK_ELEMENTS // max(1, cols))
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        out[start:stop] = source.chunk(start, stop)[:, : int(width)]
    return out


def _iter_flat_chunks(source, width: int):
    rows = int(source.shape[0])
    cols = int(source.shape[1])
    chunk_rows = max(1, _SORT_CHUNK_ELEMENTS // max(1, cols))
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        yield source.chunk(start, stop)[:, :width].reshape(-1)


def _tables_from_rank_values(rank_values: Dict[int, torch.Tensor], requests) -> torch.Tensor:
    rows = []
    for table_index in range(codec.AAAC_NUM_TABLES):
        entries = []
        for index in range(codec.AAAC_TABLE_SIZE):
            lo, hi, frac = requests[table_index * codec.AAAC_TABLE_SIZE + index]
            lo_value = rank_values[lo]
            if lo == hi:
                entries.append(lo_value.clone())
            else:
                entries.append(lo_value * (1.0 - frac) + rank_values[hi] * frac)
        rows.append(torch.stack(entries))
    return torch.stack(rows)


def _initial_tables_direct(values: torch.Tensor, width: int) -> torch.Tensor:
    if width == int(values.shape[1]):
        flat = values.reshape(-1)
    else:
        flat = values[:, :width].reshape(-1)
    sorted_values, _ = torch.sort(flat, stable=True)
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


def _initial_tables(normalized, width: int = None) -> torch.Tensor:
    """FP64 quantile initial tables with bounded sort scratch.

    Small inputs keep one stable sort.  Larger inputs locate the required
    order statistics with a bounded histogram, collect only the target bins and
    sort those candidates.  A pathological concentrated distribution falls back
    to the direct sort so every value stays bitwise identical to that oracle.
    """

    source = _rows_source(normalized)
    if width is None:
        width = int(source.shape[1])
    numel = int(source.shape[0]) * int(width)
    if numel == 0:
        raise ValueError("AAAC normalized weight must be non-empty.")
    if numel <= _SORT_CHUNK_ELEMENTS:
        return _initial_tables_direct(_materialize_rows(source, width), width)
    requests = _rank_requests(numel)
    ranks = sorted({lo for lo, _, _ in requests} | {hi for _, hi, _ in requests})

    # First pass: value range.  Only scalar reductions survive this pass.
    min_v = None
    max_v = None
    for chunk in _iter_flat_chunks(source, width):
        lo, hi = chunk.aminmax()
        min_v = lo if min_v is None else torch.minimum(min_v, lo)
        max_v = hi if max_v is None else torch.maximum(max_v, hi)
    min_scalar = float(min_v.item())
    max_scalar = float(max_v.item())
    span = max_scalar - min_scalar
    if not math.isfinite(span) or span <= 0.0:
        return _initial_tables_direct(_materialize_rows(source, width), width)

    bins = _HISTOGRAM_BINS
    inv = bins / span
    hist = torch.zeros(bins, dtype=torch.int64, device=source.device)
    for chunk in _iter_flat_chunks(source, width):
        idx = torch.floor((chunk - min_scalar) * inv).to(torch.int64)
        idx.clamp_(0, bins - 1)
        hist += torch.bincount(idx, minlength=bins)

    cumulative = hist.cumsum(0)
    rank_t = torch.tensor(ranks, dtype=torch.int64, device=source.device)
    rank_bins = torch.searchsorted(cumulative, rank_t, right=True)
    offsets = torch.where(
        rank_bins > 0,
        cumulative[rank_bins.clamp(min=0) - 1],
        torch.zeros_like(rank_t),
    )
    rank_bin_list = rank_bins.tolist()
    rank_offset_list = offsets.tolist()
    counts = hist[rank_bins]
    per_bin_limit = _HISTOGRAM_COLLECT_LIMIT // 2
    large_bins = sorted({b for b, count in zip(rank_bin_list, counts.tolist()) if count > per_bin_limit})

    # A large bin can still be trivial when every value in it is identical.
    uniform_values: Dict[int, torch.Tensor] = {}
    if large_bins:
        large_min = torch.full((len(large_bins),), float("inf"), dtype=torch.float64, device=source.device)
        large_max = torch.full((len(large_bins),), float("-inf"), dtype=torch.float64, device=source.device)
        # Compare membership against the same linear bin map used above.
        for chunk in _iter_flat_chunks(source, width):
            idx = torch.floor((chunk - min_scalar) * inv).to(torch.int64)
            idx.clamp_(0, bins - 1)
            for j, b in enumerate(large_bins):
                mask = idx == b
                if bool(mask.any()):
                    values_b = chunk[mask]
                    lo_b, hi_b = values_b.aminmax()
                    large_min[j] = torch.minimum(large_min[j], lo_b)
                    large_max[j] = torch.maximum(large_max[j], hi_b)
        for j, b in enumerate(large_bins):
            if not bool(torch.isfinite(large_min[j])):
                raise RuntimeError("AAAC histogram target bin unexpectedly empty")
            if bool((large_min[j] == large_max[j]).item()):
                uniform_values[b] = large_min[j].clone()
            else:
                return _initial_tables_direct(_materialize_rows(source, width), width)

    remaining_ranks = [r for r, b in zip(ranks, rank_bin_list) if b not in uniform_values]
    if not remaining_ranks:
        rank_values = {r: uniform_values[b].clone() for r, b in zip(ranks, rank_bin_list)}
        return _tables_from_rank_values(rank_values, requests)

    target_bins = torch.tensor(
        sorted({b for b in rank_bin_list if b not in uniform_values}),
        dtype=torch.int64,
        device=source.device,
    )
    total_candidates = int(hist[target_bins].sum().item())
    if total_candidates > _HISTOGRAM_COLLECT_LIMIT:
        return _initial_tables_direct(_materialize_rows(source, width), width)

    values_list = []
    ids_list = []
    num_targets = target_bins.numel()
    for chunk in _iter_flat_chunks(source, width):
        idx = torch.floor((chunk - min_scalar) * inv).to(torch.int64)
        idx.clamp_(0, bins - 1)
        target_index = torch.searchsorted(target_bins, idx)
        target_index_clamped = target_index.clamp(max=num_targets - 1)
        hit = (target_index < num_targets) & (target_bins[target_index_clamped] == idx)
        values_list.append(chunk[hit])
        ids_list.append(target_index_clamped[hit])

    all_values = (
        torch.cat(values_list) if values_list else torch.empty((0,), dtype=torch.float64, device=source.device)
    )
    all_ids = torch.cat(ids_list) if ids_list else torch.empty((0,), dtype=torch.int64, device=source.device)
    sorted_bins: Dict[int, torch.Tensor] = {}
    for j, b_tensor in enumerate(target_bins.tolist()):
        b = int(b_tensor)
        candidates = all_values[all_ids == j]
        expected = int(hist[b].item())
        if int(candidates.numel()) != expected:
            raise RuntimeError("AAAC histogram candidate count mismatch")
        sorted_bins[b] = torch.sort(candidates, stable=True).values

    rank_values: Dict[int, torch.Tensor] = {}
    for rank, b, offset in zip(ranks, rank_bin_list, rank_offset_list):
        if b in uniform_values:
            rank_values[rank] = uniform_values[b].clone()
        else:
            rank_values[rank] = sorted_bins[b][rank - offset].clone()
    return _tables_from_rank_values(rank_values, requests)


def _nearest_codes(
    values: torch.Tensor,
    table: torch.Tensor,
    *,
    return_codes: bool = True,
    return_distance: bool = True,
    code_dtype: torch.dtype = torch.int64,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Nearest entry indices and squared distances with lowest-index tie breaking.

    The search reuses one difference plane and updates ``best`` and ``codes`` in
    place, so peak scratch is three value-sized planes regardless of the
    codebook width.  Ties keep the lowest index because ``better`` is a strict
    comparison and the loop visits entries in ascending order.
    """

    best = torch.full_like(values, float("inf"))
    codes = torch.zeros(values.shape, dtype=code_dtype, device=values.device) if return_codes else None
    diff = torch.empty_like(values)
    better = torch.empty(values.shape, dtype=torch.bool, device=values.device)
    for index in range(codec.AAAC_TABLE_SIZE):
        torch.sub(values, table[index], out=diff)
        torch.mul(diff, diff, out=diff)
        torch.lt(diff, best, out=better)
        torch.minimum(best, diff, out=best)
        if codes is not None:
            codes.masked_fill_(better, index)
    return codes, best if return_distance else None


def _assign(
    tables: torch.Tensor,
    normalized,
    column_weight: torch.Tensor,
    selection_group_size: int,
    *,
    return_codes: bool = False,
    packed_codes: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float, Optional[torch.Tensor]]:
    """Choose one of the two tables per selection group and nearest entry.

    Only one table's distance plane is live at a time.  Group errors double as
    the objective total, so no full weighted-distance plane survives.  The
    final call can write nibble-packed codes straight into ``packed_codes``
    instead of materializing an INT64 code matrix.
    """

    rows, padded = normalized.shape
    groups = padded // selection_group_size
    col_groups = torch.arange(padded, device=normalized.device) // selection_group_size
    chunk_rows = max(1, min(rows, _ROW_CHUNK_ELEMENTS // max(1, padded)))
    sigma = torch.zeros((rows, groups), dtype=torch.bool, device=normalized.device)

    need_codes = return_codes or packed_codes is not None
    code_dtype = torch.int64 if return_codes else torch.uint8
    codes_all = torch.zeros((rows, padded), dtype=torch.int64, device=normalized.device) if return_codes else None
    total = torch.zeros((), dtype=torch.float64, device=normalized.device)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        values = normalized.chunk(start, stop)
        chunk_len = stop - start
        code0, dist0 = _nearest_codes(values, tables[0], return_codes=need_codes, code_dtype=code_dtype)
        dist0.mul_(column_weight.unsqueeze(0))
        err0 = dist0.reshape(chunk_len, groups, selection_group_size).sum(dim=-1)
        del dist0
        code1, dist1 = _nearest_codes(values, tables[1], return_codes=need_codes, code_dtype=code_dtype)
        dist1.mul_(column_weight.unsqueeze(0))
        err1 = dist1.reshape(chunk_len, groups, selection_group_size).sum(dim=-1)
        del dist1
        chosen = err1 < err0
        sigma[start:stop] = chosen
        total.add_(torch.where(chosen, err1, err0).sum())
        if packed_codes is not None:
            chosen_cols = chosen[:, col_groups]
            selected = torch.where(chosen_cols, code1, code0)
            low = selected[:, 0::2] & 0x0F
            high = selected[:, 1::2] & 0x0F
            packed_codes[start:stop] = low | (high << 4)
            del chosen_cols, selected, low, high
        elif codes_all is not None:
            chosen_cols = chosen[:, col_groups]
            codes_all[start:stop] = torch.where(chosen_cols, code1, code0)
            del chosen_cols
        del code0, code1, err0, err1
    return sigma, float(total.item()), codes_all


def _update_tables(
    tables: torch.Tensor,
    sigma: torch.Tensor,
    normalized,
    column_weight: torch.Tensor,
    selection_group_size: int,
    inner_iters: int,
) -> torch.Tensor:
    rows, padded = normalized.shape
    chunk_rows = max(1, min(rows, _ROW_CHUNK_ELEMENTS // max(1, padded)))
    updated = tables.clone()
    for table_index in range(2):
        current = tables[table_index].clone()
        for _ in range(inner_iters):
            sum_weights = torch.zeros(codec.AAAC_TABLE_SIZE, dtype=torch.float64, device=normalized.device)
            sum_weighted = torch.zeros(codec.AAAC_TABLE_SIZE, dtype=torch.float64, device=normalized.device)
            for start in range(0, rows, chunk_rows):
                stop = min(start + chunk_rows, rows)
                values = normalized.chunk(start, stop)
                assigned = (sigma[start:stop] == bool(table_index)).repeat_interleave(selection_group_size, dim=1)
                assigned.logical_and_(column_weight.unsqueeze(0) > 0)
                if not bool(assigned.any()):
                    del assigned
                    continue
                points = values[assigned]
                weights = column_weight.unsqueeze(0).expand_as(values)[assigned]
                del assigned
                point_codes, _ = _nearest_codes(
                    points,
                    current,
                    return_distance=False,
                    code_dtype=torch.uint8,
                )
                # Deterministic per-bucket sums: stable bucket sort followed by
                # segment reductions in sorted order.  The two operands are
                # reduced one at a time so only one gathered plane is live.
                order = torch.argsort(point_codes, stable=True)
                counts = torch.bincount(point_codes, minlength=codec.AAAC_TABLE_SIZE)
                nonempty = counts > 0
                lengths = counts[nonempty]
                sorted_weights = weights.index_select(0, order)
                del weights
                totals = torch.zeros(
                    (codec.AAAC_TABLE_SIZE, 2),
                    dtype=torch.float64,
                    device=normalized.device,
                )
                totals[nonempty, 0] = torch.segment_reduce(sorted_weights, "sum", lengths=lengths)
                sorted_points = points.index_select(0, order)
                del points
                sorted_weights.mul_(sorted_points)
                del sorted_points
                totals[nonempty, 1] = torch.segment_reduce(sorted_weights, "sum", lengths=lengths)
                sum_weights.add_(totals[:, 0])
                sum_weighted.add_(totals[:, 1])
                del point_codes, order, counts, nonempty, lengths, sorted_weights, totals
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
    group_size: int,
    selection_group_size: int,
    reason: str,
    *,
    return_quantized_weight: bool = True,
) -> AAACQuantResult:
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    padded = codec.padded_in_features(in_features, group_size)
    unit_scale, _ = codec.encode_scales(weight.new_zeros((1, 1)), group_size, selection_group_size)
    scale_bytes = unit_scale.expand(out_features, padded // group_size, -1).contiguous()
    indices = torch.zeros((out_features, padded // 2), dtype=torch.uint8, device=weight.device)
    tables = torch.zeros((2, codec.AAAC_TABLE_SIZE), dtype=torch.bfloat16, device=weight.device)
    selection_groups = padded // selection_group_size
    if selection_group_size < group_size:
        sigma = torch.zeros((out_features, selection_groups), dtype=torch.bool, device=weight.device)
        selection = codec.pack_selection(sigma)
    else:
        selection = torch.empty((0,), dtype=torch.uint8, device=weight.device)
    quantized = (
        torch.zeros((out_features, in_features), dtype=torch.float32, device=weight.device)
        if return_quantized_weight
        else None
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


def _objective_chunk(
    weight_chunk: torch.Tensor,
    decoded_chunk: torch.Tensor,
    importance: torch.Tensor,
) -> torch.Tensor:
    """FP64 activation-weighted squared error for one bounded row chunk."""

    diff = decoded_chunk.to(torch.float64) - weight_chunk.to(torch.float64)
    diff.square_()
    diff.mul_(importance.unsqueeze(0))
    return diff.sum()


def _objective_from_decoded(
    weight: torch.Tensor,
    importance: torch.Tensor,
    decoded: torch.Tensor,
) -> float:
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    imp = importance.to(device=decoded.device, dtype=torch.float64)
    chunk_rows = max(1, min(out_features, _OBJECTIVE_CHUNK_ELEMENTS // max(1, in_features)))
    total = torch.zeros((), dtype=torch.float64, device=decoded.device)
    for start in range(0, out_features, chunk_rows):
        stop = min(start + chunk_rows, out_features)
        total.add_(_objective_chunk(weight[start:stop], decoded[start:stop], imp))
    return float(total.item())


def _objective_from_payload(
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
    """Score a packed payload in the same bounded row chunks as a full decode."""

    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    imp = importance.to(device=indices.device, dtype=torch.float64)
    chunk_rows = max(1, min(out_features, _OBJECTIVE_CHUNK_ELEMENTS // max(1, in_features)))
    total = torch.zeros((), dtype=torch.float64, device=indices.device)
    for start in range(0, out_features, chunk_rows):
        stop = min(start + chunk_rows, out_features)
        decoded = codec.decode_weight_tile(
            indices,
            scales,
            tables,
            selection,
            out_features=out_features,
            in_features=in_features,
            group_size=int(group_size),
            selection_group_size=int(selection_group_size),
            row_start=start,
            row_end=stop,
            dtype=torch.float32,
        )
        total.add_(_objective_chunk(weight[start:stop], decoded, imp))
        del decoded
    return float(total.item())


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
    tile_rows = max(1, _OBJECTIVE_CHUNK_ELEMENTS // max(1, in_features))
    imp = importance.to(device=indices.device, dtype=torch.float64)
    total = torch.zeros((), dtype=torch.float64, device=indices.device)
    for start in range(0, out_features, tile_rows):
        stop = min(start + tile_rows, out_features)
        decoded = codec.decode_weight_tile(
            indices,
            scales,
            tables,
            selection_arg,
            out_features=out_features,
            in_features=in_features,
            group_size=int(group_size),
            selection_group_size=int(selection_group_size),
            row_start=start,
            row_end=stop,
            dtype=torch.float32,
        )
        total.add_(_objective_chunk(weight[start:stop], decoded, imp))
    return float(total.item())


def aaac_solve(
    weight: torch.Tensor,
    importance: torch.Tensor,
    *,
    group_size: int = 128,
    selection_group_size: int = 16,
    outer_iters: int = 3,
    inner_iters: int = 10,
    return_quantized_weight: bool = True,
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
    device = weight.device
    imp = importance.to(device=device, dtype=torch.float64)
    if not bool((imp > 0).any()):
        return _skipped_result(
            weight,
            group_size,
            selection_group_size,
            "zero_importance",
            return_quantized_weight=return_quantized_weight,
        )

    padded = codec.padded_in_features(in_features, group_size)
    scale_bytes, scale_values = codec.encode_scales(weight, group_size, selection_group_size)
    scales_positive = scale_values.to(device=device, dtype=torch.float64)
    normalized = _NormalizedRows(weight, scales_positive, in_features, padded, group_size)
    column_weight = torch.zeros(padded, dtype=torch.float64, device=device)
    column_weight[:in_features] = imp

    tables = _initial_tables(normalized, in_features)
    objective_history: List[float] = []

    sigma, objective, _ = _assign(tables, normalized, column_weight, selection_group_size)
    objective_history.append(objective)
    for _ in range(outer_iters):
        tables = _update_tables(tables, sigma, normalized, column_weight, selection_group_size, inner_iters)
        sigma, objective, _ = _assign(tables, normalized, column_weight, selection_group_size)
        objective_history.append(objective)

    # Round the final codebooks to BF16 and redo selection and codes from scratch.
    encoded_tables = codec.encode_tables(tables)
    rounded_tables = codec.decode_tables(encoded_tables).to(device=device, dtype=torch.float64)
    indices = torch.empty((out_features, padded // 2), dtype=torch.uint8, device=device)
    sigma, _, _ = _assign(
        rounded_tables,
        normalized,
        column_weight,
        selection_group_size,
        packed_codes=indices,
    )
    tail_byte = in_features // 2
    if in_features % 2:
        indices[:, tail_byte] = indices[:, tail_byte] & 0x0F
        if tail_byte + 1 < indices.shape[1]:
            indices[:, tail_byte + 1 :] = 0
    elif tail_byte < indices.shape[1]:
        indices[:, tail_byte:] = 0
    if selection_group_size == group_size:
        scale_bytes, _ = codec.encode_scales(weight, group_size, selection_group_size, selection=sigma)
    selection = _packed_selection(sigma, group_size, selection_group_size)
    selection_arg = None if selection_group_size == group_size else selection
    if return_quantized_weight:
        decoded = torch.empty((out_features, in_features), dtype=torch.float32, device=device)
        tile_rows = max(1, (1 << 20) // max(1, padded))
        for start in range(0, out_features, tile_rows):
            stop = min(start + tile_rows, out_features)
            decoded[start:stop] = codec.decode_weight_tile(
                indices,
                scale_bytes,
                encoded_tables,
                selection_arg,
                out_features=out_features,
                in_features=in_features,
                group_size=group_size,
                selection_group_size=selection_group_size,
                row_start=start,
                row_end=stop,
                dtype=torch.float32,
            )
        objective = _objective_from_decoded(weight, importance, decoded)
    else:
        decoded = None
        objective = _objective_from_payload(
            weight,
            importance,
            indices,
            scale_bytes,
            encoded_tables,
            selection_arg,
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
            chunks = [(device, tensor) for device, tensor in self._importance_chunks.items()]
        total = torch.zeros((self.columns,), dtype=torch.float64, device=self.dev)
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
            raise ValueError(f"AAAC.add_batch expected {self.columns} input features, got {inp.shape[-1]}.")
        if not bool(torch.isfinite(inp).all()):
            raise ValueError("AAAC.add_batch input contains non-finite values.")
        rows = inp.reshape(-1, self.columns)
        total_rows = int(rows.shape[0])
        if row_weights is not None:
            if not isinstance(row_weights, torch.Tensor):
                raise ValueError("AAAC.add_batch row_weights must be a tensor.")
            weights = row_weights.reshape(-1)
            if int(weights.numel()) != total_rows:
                raise ValueError(f"AAAC.add_batch row_weights has {weights.numel()} entries, expected {total_rows}.")
            if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
                raise ValueError("AAAC.add_batch row_weights must be finite and non-negative.")
        else:
            weights = None

        # Accumulate squared inputs in bounded FP64 row chunks.  The previous
        # path materialized the whole batch in FP64 and then squared it, twice
        # the activation plane at FP64 width.
        chunk_rows = max(1, _IMPORTANCE_CHUNK_ELEMENTS // max(1, self.columns))
        contribution = torch.zeros((self.columns,), dtype=torch.float64, device=inp.device)
        for start in range(0, total_rows, chunk_rows):
            stop = min(start + chunk_rows, total_rows)
            chunk = rows[start:stop].to(device=inp.device, dtype=torch.float64)
            squared = chunk * chunk
            if weights is not None:
                weight_chunk = weights[start:stop].to(device=inp.device, dtype=torch.float64)
                squared.mul_(weight_chunk.unsqueeze(1))
                del weight_chunk
            contribution.add_(squared.sum(dim=0))
            del chunk, squared
        if not bool(torch.isfinite(contribution).all()):
            raise ValueError("AAAC.add_batch accumulated non-finite importance.")
        device = inp.device
        with self.lock:
            self.fwd_counter += 1
            chunk = self._importance_chunks.get(device)
            if chunk is None:
                chunk = torch.zeros((self.columns,), dtype=torch.float64, device=device)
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
        group_size = getattr(self.qcfg, "group_size", 128)
        selection_group_size = getattr(self.qcfg, "selection_group_size", 16)
        outer_iters = getattr(self.qcfg, "outer_iters", 3)
        inner_iters = getattr(self.qcfg, "inner_iters", 10)
        return_quantized_weight = bool(getattr(self, "return_quantized_weight", True))
        if self.nsamples == 0:
            result = aaac_solve(
                weight,
                torch.zeros_like(importance),
                group_size=group_size,
                selection_group_size=selection_group_size,
                outer_iters=outer_iters,
                inner_iters=inner_iters,
                return_quantized_weight=return_quantized_weight,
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
                return_quantized_weight=return_quantized_weight,
            )
        duration = time.time() - start
        loss = float(result.stats.get("objective", 0.0))
        result.stats["loss"] = loss
        result.stats["nsamples"] = int(self.nsamples)
        result.stats["duration"] = float(duration)
        return result, duration, loss
