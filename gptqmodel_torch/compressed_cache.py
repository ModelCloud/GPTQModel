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

    def _optional_state(self, key):
        value = self._read_state(key)
        if value is not None:
            return value
        # A newly admitted row can share a batch with one that already has
        # state. Streams that omitted their tail on an update keep the old one.
        rows = [
            next((page.layers[key] for page in reversed(req.pages) if key in page.layers), None)
            for req in self.requests
        ]
        template = next((row for row in rows if row is not None), None)
        if template is None:
            return None
        return torch.stack([torch.zeros_like(template) if row is None else row for row in rows])

    def get_linear_cache(self, layer_idx):
        return self._optional_state(("linear", layer_idx))

    def set_linear_cache(self, layer_idx, linear_cache):
        self._write_state(("linear", layer_idx), linear_cache)

    def get_compression_tail(self, layer_idx, name="indexer"):
        return self._optional_state(("compression_tail", layer_idx, name))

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
        max_width = 0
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
            max_width = max(max_width, *(entry.values.size(0) for entry in history))

        if tail is not None:
            self._write_state(("compression_tail", layer_idx, name), tail)

        # Extra slots receive unused page entries. Unique destinations avoid
        # duplicate scatter writes or a host synchronization to read row lengths.
        merged = states.new_zeros((len(histories), capacity + max_width, *states.shape[2:]))
        offsets = torch.arange(max_width, device=states.device)
        for row, history in zip(merged, histories):
            for entry in history:
                local = offsets[: entry.values.size(0)]
                indices = entry.first_group + local
                live = (indices < entry.end_group) & (indices < capacity)
                row.index_copy_(0, torch.where(live, indices, capacity + local), entry.values)
        return merged[:, :capacity].contiguous()
