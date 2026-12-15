# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Page-backed compressed attention streams and MiniMax lightning state."""

from dataclasses import dataclass

import torch


def update_dense_compressed_states(previous, states, counts, query_length, group_size):
    """Replace the current group candidates at each row's unpadded offset."""
    starts = counts[:, -query_length - 1].long() // group_size
    capacity = (counts.size(1) + group_size - 2) // group_size
    # The padded slots accept candidates beyond the final capacity without
    # reading row lengths back from the device.
    history = states.new_zeros(states.size(0), capacity + states.size(1), states.size(2))
    if previous is not None:
        history[:, :previous.size(1)] = previous
    slots = starts[:, None] + torch.arange(states.size(1), device=states.device)
    history.scatter_(1, slots[..., None].expand_as(states), states)
    return history[:, :capacity].contiguous()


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
        # Later pages overwrite earlier pages at overlapping group indices, so a
        # stable sort keeps history order and the last duplicate writer wins.
        tail_shape = states.shape[2:]
        device = states.device
        merged = states.new_zeros((len(histories), capacity, *tail_shape))
        for row, history in zip(merged, histories):
            if not history:
                continue
            widths = [entry.values.size(0) for entry in history]
            total = sum(widths)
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
            # Keep each live index's last writer; move all other slots to unique
            # discarded sentinel positions.
            final_keys = torch.where(
                is_last & (sorted_keys < capacity), sorted_keys, capacity + positions[order]
            )
            buffer = states.new_zeros((capacity + total, *tail_shape))
            buffer.index_copy_(0, final_keys, values[order])
            row.copy_(buffer[:capacity])
        return merged
