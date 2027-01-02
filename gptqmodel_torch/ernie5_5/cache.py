# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 5.5 base and draft caches with row-wise retention and rollback."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


def _clone_tensor(value):
    return None if value is None else value.clone()


@dataclass
class HCARowState:
    raw: torch.Tensor | None = None
    raw_positions: list[int] = field(default_factory=list)
    summaries: list[tuple[int, torch.Tensor]] = field(default_factory=list)
    pending_start: int = 0
    pending_values: torch.Tensor | None = None
    pending_gates: torch.Tensor | None = None

    def clone(self):
        return HCARowState(
            raw=_clone_tensor(self.raw),
            raw_positions=list(self.raw_positions),
            summaries=[(index, value.clone()) for index, value in self.summaries],
            pending_start=self.pending_start,
            pending_values=_clone_tensor(self.pending_values),
            pending_gates=_clone_tensor(self.pending_gates),
        )


@dataclass
class MLARowState:
    latent: torch.Tensor | None = None
    rotary: torch.Tensor | None = None
    index_key: torch.Tensor | None = None

    def clone(self):
        return MLARowState(
            latent=_clone_tensor(self.latent),
            rotary=_clone_tensor(self.rotary),
            index_key=_clone_tensor(self.index_key),
        )


class _CacheLayer:
    def __init__(self, kind, *, window=4, ratio=128):
        self.kind = kind
        self.window = window
        self.ratio = ratio
        self.rows = []

    def ensure_batch(self, batch):
        if len(self.rows) == batch:
            return
        if len(self.rows) == 0:
            self.rows = [None] * batch
            return
        raise ValueError("ERNIE cache batch size differs from the input")

    def clone(self):
        copy = _CacheLayer(self.kind, window=self.window, ratio=self.ratio)
        copy.rows = [
            None if row is None else row.clone()
            for row in self.rows
        ]
        return copy


class ErnieCache:
    """Per-row cache for HCA compression and MLA history."""
    supports_beam_reorder = True


    def __init__(self, config_or_layers=0, *, schedule=None, window=None):
        if isinstance(config_or_layers, int):
            count = config_or_layers
            if schedule is None:
                schedule = tuple(-2 for _ in range(count))
            if window is None:
                window = 4
        else:
            config = config_or_layers
            count = config.num_hidden_layers
            schedule = tuple(config.compress_ratios) if schedule is None else tuple(schedule)
            window = config.sliding_window if window is None else window
        if len(schedule) != count:
            raise ValueError("ERNIE cache schedule length differs from its layer count")
        if any(ratio not in (128, -2) for ratio in schedule):
            raise ValueError("ERNIE cache schedule entries must be 128 or -2")
        if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
            raise ValueError("ERNIE cache window must be a positive integer")
        self.row_lengths: list[int] = []
        self.batch_size: int | None = None
        self.layers = []
        for ratio in schedule:
            kind = "mla" if ratio == -2 else "hca"
            self.layers.append(_CacheLayer(kind, window=window, ratio=128 if kind == "hca" else 128))
        self._layer_ratios = tuple(schedule)

    @property
    def schedule(self):
        return self._layer_ratios

    def _check_layer(self, layer_idx):
        if (
            not isinstance(layer_idx, int)
            or isinstance(layer_idx, bool)
            or layer_idx < 0
            or layer_idx >= len(self.layers)
        ):
            raise IndexError(f"Invalid ERNIE cache layer index {layer_idx!r}")

    def ensure_batch(self, batch):
        if not isinstance(batch, int) or isinstance(batch, bool) or batch <= 0:
            raise ValueError("ERNIE cache batch size must be positive")
        if self.batch_size is not None and self.batch_size != batch:
            raise ValueError("ERNIE cache batch size differs from the input")
        if self.batch_size is None:
            self.batch_size = batch
            self.row_lengths = [0] * batch
            for layer in self.layers:
                layer.ensure_batch(batch)

    def row_state(self, layer_idx, row):
        self._check_layer(layer_idx)
        layer = self.layers[layer_idx]
        if layer.rows[row] is None:
            layer.rows[row] = HCARowState() if layer.kind == "hca" else MLARowState()
        return layer.rows[row]

    def get_seq_length(self, layer_idx=0):
        self._check_layer(layer_idx)
        return max(self.row_lengths) if self.row_lengths else 0

    def snapshot(self):
        layers = []
        for layer in self.layers:
            copy = _CacheLayer(layer.kind, window=layer.window, ratio=layer.ratio)
            copy.rows = [None if row is None else row.clone() for row in layer.rows]
            layers.append(copy)
        return {
            "row_lengths": list(self.row_lengths),
            "batch_size": self.batch_size,
            "layers": layers,
            "schedule": self._layer_ratios,
        }

    def restore(self, snapshot):
        if snapshot["schedule"] != self._layer_ratios:
            raise ValueError("ERNIE cache snapshot schedule differs")
        self.row_lengths = list(snapshot["row_lengths"])
        self.batch_size = snapshot["batch_size"]
        self.layers = []
        for layer in snapshot["layers"]:
            copy = _CacheLayer(layer.kind, window=layer.window, ratio=layer.ratio)
            copy.rows = [None if row is None else row.clone() for row in layer.rows]
            self.layers.append(copy)

    def reorder(self, beam_idx):
        values = beam_idx.tolist() if isinstance(beam_idx, torch.Tensor) else list(beam_idx)
        if self.batch_size is None or len(values) != self.batch_size:
            raise ValueError("ERNIE cache reorder requires one index per row")
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            or value < 0 or value >= self.batch_size
            for value in values
        ):
            raise ValueError("ERNIE cache reorder index is out of range")
        self.row_lengths = [self.row_lengths[value] for value in values]
        for layer in self.layers:
            rows = []
            for value in values:
                row = layer.rows[value]
                rows.append(None if row is None else row.clone())
            layer.rows = rows
        return self

    def reorder_cache(self, beam_idx):
        return self.reorder(beam_idx)

    def _truncated_row(self, layer, row, target, current, position):
        state = layer.rows[row]
        if state is None:
            return None
        if layer.kind == "mla":
            if target == current:
                return state
            if target < 0 or target > current:
                raise ValueError("ERNIE MLA rollback target is out of range")
            return MLARowState(
                latent=None if state.latent is None else state.latent[:target].clone(),
                rotary=None if state.rotary is None else state.rotary[:target].clone(),
                index_key=None if state.index_key is None else state.index_key[:target].clone(),
            )
        # HCA: verify the next local keys remain present.
        required = list(range(max(0, target - layer.window + 1), target))
        available = set(state.raw_positions)
        missing = [p for p in required if p not in available]
        if missing:
            raise ValueError("ERNIE cache rollback requires evicted HCA raw values")
        if target < state.pending_start and target % layer.ratio:
            raise ValueError("ERNIE cache rollback requires unavailable compression history")
        keep_raw = [i for i, p in enumerate(state.raw_positions) if p < target]
        raw_positions = [state.raw_positions[i] for i in keep_raw]
        raw = None if state.raw is None else state.raw[keep_raw].clone()
        summaries = [(index, value.clone()) for index, value in state.summaries if (index + 1) * layer.ratio <= target]
        if target >= state.pending_start:
            keep = target - state.pending_start
            if keep == 0:
                pending_values = None
                pending_gates = None
            else:
                pending_values = (
                    None if state.pending_values is None else state.pending_values[:, :keep].clone()
                )
                pending_gates = (
                    None if state.pending_gates is None else state.pending_gates[:, :keep].clone()
                )
            pending_start = state.pending_start
        else:
            pending_values = None
            pending_gates = None
            pending_start = target
        return HCARowState(
            raw=raw, raw_positions=raw_positions, summaries=summaries,
            pending_start=pending_start, pending_values=pending_values, pending_gates=pending_gates,
        )

    def rollback(self, lengths):
        values = lengths.tolist() if isinstance(lengths, torch.Tensor) else list(lengths)
        if self.batch_size is None or len(values) != self.batch_size:
            raise ValueError("ERNIE rollback requires one length per row")
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            or value < 0 or value > self.row_lengths[row]
            for row, value in enumerate(values)
        ):
            raise ValueError("ERNIE rollback length is out of range")
        staged = []
        for layer in self.layers:
            rows = []
            for row, target in enumerate(values):
                rows.append(self._truncated_row(layer, row, target, self.row_lengths[row], row))
            staged.append(rows)
        for layer, rows in zip(self.layers, staged):
            layer.rows = rows
        self.row_lengths = list(values)
        return self

    def crop(self, tokens_to_remove):
        if (
            not isinstance(tokens_to_remove, int)
            or isinstance(tokens_to_remove, bool)
            or tokens_to_remove < 0
        ):
            raise ValueError("ERNIE crop count must be a nonnegative integer")
        if self.batch_size is None:
            return self
        targets = [max(0, length - tokens_to_remove) for length in self.row_lengths]
        return self.rollback(targets)

    def reset(self):
        self.row_lengths = []
        self.batch_size = None
        for layer in self.layers:
            layer.rows = []
        return self


class _DraftRow:
    def __init__(self):
        self.context: torch.Tensor | None = None
        self.context_positions: list[int] = []
        self.pending_ids: torch.Tensor | None = None
        self.pending_logits: torch.Tensor | None = None
        self.pending_confidence: torch.Tensor | None = None
        self.pending_queries: int = 0
        self.pending_accepted: list[int] = []

    def clone(self):
        copy = _DraftRow()
        copy.context = _clone_tensor(self.context)
        copy.context_positions = list(self.context_positions)
        copy.pending_ids = _clone_tensor(self.pending_ids)
        copy.pending_logits = _clone_tensor(self.pending_logits)
        copy.pending_confidence = _clone_tensor(self.pending_confidence)
        copy.pending_queries = self.pending_queries
        copy.pending_accepted = list(self.pending_accepted)
        return copy


class ErnieDraftCache:
    """Separate draft cache holding verified projected context and pending proposals."""
    supports_beam_reorder = True


    def __init__(self, config=None):
        self.batch_size = None
        self.rows = []
        self.layers = []
        self.block_size = 0 if config is None else int(config.dspark_block_size)
        self.window = 0 if config is None else int(config.sliding_window)
        self.num_layers = 0 if config is None else len(config.dspark_target_layer_ids)

    def ensure_batch(self, batch):
        if not isinstance(batch, int) or isinstance(batch, bool) or batch <= 0:
            raise ValueError("ERNIE draft cache batch size must be positive")
        if self.batch_size is not None and self.batch_size != batch:
            raise ValueError("ERNIE draft cache batch size differs from the input")
        if self.batch_size is None:
            self.batch_size = batch
            self.rows = [_DraftRow() for _ in range(batch)]

    def row(self, index):
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise IndexError("Invalid ERNIE draft cache row")
        if self.batch_size is None:
            self.ensure_batch(index + 1)
        return self.rows[index]

    def snapshot(self):
        return {
            "batch_size": self.batch_size,
            "rows": [row.clone() for row in self.rows],
            "block_size": self.block_size,
            "window": self.window,
            "num_layers": self.num_layers,
        }

    def restore(self, snapshot):
        if (
            snapshot["block_size"] != self.block_size
            or snapshot["window"] != self.window
            or snapshot["num_layers"] != self.num_layers
        ):
            raise ValueError("ERNIE draft cache snapshot geometry differs")
        self.batch_size = snapshot["batch_size"]
        self.rows = [row.clone() for row in snapshot["rows"]]
        self.block_size = snapshot["block_size"]
        self.window = snapshot["window"]
        self.num_layers = snapshot["num_layers"]

    def reset(self):
        self.batch_size = None
        self.rows = []
        return self

    def reorder(self, beam_idx):
        values = beam_idx.tolist() if isinstance(beam_idx, torch.Tensor) else list(beam_idx)
        if self.batch_size is None or len(values) != self.batch_size:
            raise ValueError("ERNIE draft cache reorder requires one index per row")
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            or value < 0 or value >= self.batch_size
            for value in values
        ):
            raise ValueError("ERNIE draft cache reorder index is out of range")
        self.rows = [self.rows[value].clone() for value in values]
        return self

    def reorder_cache(self, beam_idx):
        return self.reorder(beam_idx)

    def commit(self, accepted):
        """Validate accepted counts for the pending block and clear it."""
        if self.batch_size is None or not self.rows:
            raise ValueError("ERNIE draft cache has no rows")
        if isinstance(accepted, torch.Tensor):
            if accepted.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8):
                raise ValueError("ERNIE draft accepted counts must be integers")
            values = [int(value) for value in accepted.flatten().tolist()]
        elif isinstance(accepted, int) and not isinstance(accepted, bool):
            values = [accepted] if self.batch_size == 1 else None
        elif isinstance(accepted, (list, tuple)):
            values = list(accepted)
        else:
            values = None
        if values is None or len(values) != self.batch_size:
            raise ValueError("ERNIE draft commit requires one accepted count per row")
        for row, count in enumerate(values):
            if isinstance(count, bool) or not isinstance(count, int):
                raise ValueError("ERNIE draft accepted count must be an integer")
            if count < 0 or count > self.block_size:
                raise ValueError("ERNIE draft accepted count is out of range")
            if self.rows[row].pending_ids is None:
                raise ValueError("ERNIE draft commit requires a pending block")
        for row, count in zip(self.rows, values):
            row.pending_ids = None
            row.pending_logits = None
            row.pending_confidence = None
            row.pending_queries = 0
            row.pending_accepted = []
        return self

    def discard(self):
        """Clear any pending proposal without extending verified context."""
        for row in self.rows:
            row.pending_ids = None
            row.pending_logits = None
            row.pending_confidence = None
            row.pending_queries = 0
            row.pending_accepted = []
        return self

    def rollback(self, positions):
        """Trim retained context to absolute positions strictly below ``positions``."""
        values = positions.tolist() if isinstance(positions, torch.Tensor) else list(positions)
        if self.batch_size is None or len(values) != self.batch_size:
            raise ValueError("ERNIE draft rollback requires one position per row")
        staged = []
        for row, target in enumerate(values):
            state = self.rows[row]
            if isinstance(target, bool) or not isinstance(target, int) or target < 0:
                raise ValueError("ERNIE draft rollback target is invalid")
            positions_row = state.context_positions
            if positions_row and target > positions_row[-1] + 1:
                raise ValueError("ERNIE draft rollback target is out of range")
            keep = sum(1 for position in positions_row if position < target)
            copy = state.clone()
            copy.context = None if copy.context is None or keep == 0 else copy.context[:keep].clone()
            copy.context_positions = copy.context_positions[:keep]
            copy.pending_ids = None
            copy.pending_logits = None
            copy.pending_confidence = None
            copy.pending_queries = 0
            copy.pending_accepted = []
            staged.append(copy)
        self.rows = staged
        return self
