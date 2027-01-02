# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Page-backed compressed attention streams and MiniMax lightning state."""

from dataclasses import dataclass

import torch


def update_dense_compressed_states(previous, states, counts, query_length, group_size):
    """Replace the current group candidates at each row's unpadded offset."""
    starts = counts[:, -query_length - 1].long() // group_size
    capacity = (counts.size(1) + group_size - 2) // group_size
    rows = states.size(0)
    # One trailing sentinel row absorbs candidates beyond the final capacity
    # without a padded copy of the whole cache; the returned prefix view is
    # still contiguous.
    sentinel = rows * capacity
    storage = states.new_zeros(sentinel + 1, states.size(2))
    history = storage[:sentinel].view(rows, capacity, states.size(2))
    if previous is not None and capacity:
        keep = min(previous.size(1), capacity)
        if keep:
            history[:, :keep] = previous[:, :keep]
    candidates = states.size(1)
    if candidates and capacity:
        if candidates == 1:
            flat_slots = starts.reshape(-1) + (
                torch.arange(rows, device=states.device) * capacity
            )
            index = torch.where(starts.reshape(-1) < capacity, flat_slots, sentinel)
            storage.index_copy_(0, index, states[:, 0, :])
            return history
        slots = starts[:, None] + torch.arange(candidates, device=states.device)
        flat_slots = slots + (
            torch.arange(rows, device=states.device) * capacity
        )[:, None]
        index = torch.where(slots < capacity, flat_slots, sentinel)
        storage.index_copy_(
            0,
            index.reshape(-1),
            states.reshape(-1, states.size(2)),
        )
    return history


@dataclass
class _CompressedPage:
    # Group indices refer to unpadded tokens. A group crossing a page boundary
    # has a tentative value in the old page and a replacement in the new page.
    first_group: torch.Tensor
    end_group: torch.Tensor
    values: torch.Tensor


class CompressedCacheMixin:
    """Compression and linear attention methods for a dispatch batch cache."""

    def get_linear_cache(self, layer_idx):
        return self._read_state(("linear", layer_idx), fill_missing=True)

    def set_linear_cache(self, layer_idx, linear_cache):
        self._write_state(("linear", layer_idx), linear_cache)

    def get_compression_tail(self, layer_idx, name="indexer"):
        return self._read_state(("compression_tail", layer_idx, name), fill_missing=True)

    def update_compressed_states(
        self, states, layer_idx, attention_mask, query_length, group_size=1, name="indexer", tail=None, groups=None
    ):
        """Replace partial groups and gather completed groups from prefix pages.

        The mask contains cumulative valid-token counts, including the count
        immediately before the query. Only the current writable page receives
        updates, even when a candidate replaces a group in a shared prefix.
        """
        stream = ("compressed", layer_idx, name)
        past_groups = attention_mask[:, -query_length - 1].long() // group_size
        candidates = states.size(1)
        page_span = (self.page_size + group_size - 1) // group_size
        capacity = (attention_mask.size(1) - 1 + group_size - 1) // group_size
        initialized = any(stream in page.layers for req in self.requests for page in req.pages)
        capacity = max(capacity, candidates) if initialized else candidates
        write_offsets = torch.arange(candidates, device=states.device)
        histories = []
        for req, first, values in zip(self.requests, past_groups, states):
            page = req.pages[-1]
            record = page.layers.get(stream)
            width = page_span + candidates
            if record is None:
                # A page-aligned full write starts at local group zero and
                # leaves no tail for decode. Keep growth below for later writes.
                if query_length == self.page_size and req.position % self.page_size == 0 and candidates:
                    width = candidates
                record = _CompressedPage(first.clone(), first.clone(), values.new_zeros((width, *values.shape[1:])))
                page.layers[stream] = record
            elif width > record.values.size(0):
                missing = width - record.values.size(0)
                record.values = torch.cat((record.values, values.new_zeros((missing, *values.shape[1:]))))
            if candidates:
                record.values.index_copy_(0, first - record.first_group + write_offsets, values)
                record.end_group = torch.maximum(record.end_group, first + candidates)
            history = [p.layers[stream] for p in req.pages if stream in p.layers]
            histories.append(history)

        if tail is not None:
            self._write_state(("compression_tail", layer_idx, name), tail)

        # Merge each row's page histories with a constant number of tensor ops.
        # Later pages overwrite earlier pages at overlapping group indices; the
        # last position that writes a group is its winner.
        tail_shape = states.shape[2:]
        device = states.device
        differentiable = torch.is_grad_enabled() and (
            states.requires_grad
            or any(entry.values.requires_grad for history in histories for entry in history)
        )
        merged = (
            states.new_zeros((len(histories), capacity, *tail_shape))
            if differentiable
            else states.new_empty((len(histories), capacity, *tail_shape))
        )
        sentinel = None
        for row, history in zip(merged, histories):
            if not history:
                if not differentiable:
                    row.zero_()
                continue
            widths = [entry.values.size(0) for entry in history]
            total = sum(widths)
            if total == 0:
                if not differentiable:
                    row.zero_()
                continue
            if differentiable:
                firsts = torch.stack([entry.first_group for entry in history]).to(device=device)
                ends = torch.stack([entry.end_group for entry in history]).to(device=device)
                width_tensor = torch.tensor(widths, dtype=torch.long, device=device)
                offsets = torch.cumsum(width_tensor, 0) - width_tensor
                positions = torch.arange(total, device=device)
                local = positions - torch.repeat_interleave(offsets, width_tensor)
                indices = torch.repeat_interleave(firsts, width_tensor) + local
                live_ends = torch.repeat_interleave(ends, width_tensor)
                values = torch.cat([entry.values for entry in history], dim=0)
                live = (indices < live_ends) & (indices < capacity)
                keys = torch.where(live, indices, capacity + positions)
                sorted_keys, order = torch.sort(keys, stable=True)
                is_last = torch.ones_like(sorted_keys, dtype=torch.bool)
                if total > 1:
                    is_last[:-1] = sorted_keys[:-1] != sorted_keys[1:]
                keep = is_last & (sorted_keys < capacity)
                row.index_copy_(0, sorted_keys[keep], values[order[keep]])
                continue

            if len(history) == 1:
                # A single page's live entries form one contiguous range, so
                # its stored rows can be indexed directly without a sort or
                # concatenated staging buffer.
                entry = history[0]
                staging = entry.values
                width = staging.size(0)
                local = torch.arange(width, device=device)
                indices = entry.first_group + local
                live = (indices < entry.end_group) & (indices < capacity)
                perm = torch.full((capacity,), width, dtype=torch.long, device=device)
                perm.index_copy_(0, indices[live], local[live])
                dead = perm == width
                perm.masked_fill_(dead, 0)
                if staging.dtype == row.dtype:
                    torch.index_select(staging, 0, perm, out=row)
                else:
                    row.copy_(torch.index_select(staging, 0, perm))
                row[dead] = 0
                continue

            firsts = torch.stack([entry.first_group for entry in history]).to(device=device)
            ends = torch.stack([entry.end_group for entry in history]).to(device=device)
            width_tensor = torch.tensor(widths, dtype=torch.long, device=device)
            offsets = torch.cumsum(width_tensor, 0) - width_tensor
            positions = torch.arange(total, device=device)
            indices = torch.repeat_interleave(firsts - offsets, width_tensor) + positions
            live_ends = torch.repeat_interleave(ends, width_tensor)
            live = (indices < live_ends) & (indices < capacity)
            # The highest position writing a live group index is its last
            # writer. Integer amax is exact and order-independent, so no sort
            # or gathered copy is needed; dead slots read the zero sentinel row.
            last = torch.full((capacity + 1,), -1, dtype=torch.long, device=device)
            last.scatter_reduce_(
                0, torch.where(live, indices, capacity), positions, reduce="amax", include_self=True
            )
            perm = last[:capacity]
            dead = perm < 0
            perm.masked_fill_(dead, total)
            if sentinel is None:
                sentinel = states.new_zeros((1, *tail_shape))
            staging = torch.cat([entry.values for entry in history] + [sentinel], dim=0)
            if staging.dtype == row.dtype:
                torch.index_select(staging, 0, perm, out=row)
            else:
                row.copy_(torch.index_select(staging, 0, perm))
            del staging
        return merged
