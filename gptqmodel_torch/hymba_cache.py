# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Logical text pages and learned memory positions for Hymba."""

from contextlib import contextmanager
from threading import Lock

import torch

from .hybrid_decoder import _HybridCache
from .paged_stream import append_stream, read_stream


def _gather_sequence(values, indices):
    return values.gather(1, indices[:, :, None].expand(-1, -1, values.size(-1)))


def _gather_kv(values, indices):
    return values.gather(2, indices[:, None, :, None].expand(-1, values.size(1), -1, values.size(-1)))


class _MemoryLayout:
    def __init__(self, count, interval):
        self.count = count
        self.interval = interval if count else 0

    def groups(self, end):
        if self.interval:
            return (end + self.interval - 1) // self.interval
        return int(end > 0)

    def text_positions(self, start, end, device):
        text = torch.arange(start, end, device=device)
        if self.interval:
            return text + (text // self.interval + 1) * self.count
        return text + self.count

    def memory_positions(self, start, end, device):
        groups = torch.arange(self.groups(start), self.groups(end), device=device)
        registers = torch.arange(self.count, device=device)
        return (groups[:, None] * (self.interval + self.count) + registers).flatten()


class _HymbaCache(_HybridCache):
    def __init__(self, windows, owner):
        super().__init__(windows)
        self.owner = owner
        self._lock = Lock()
        self._incomplete = False
        self.text_positions = self.memory_positions = self.padding = None
        self.registers = {}

    @contextmanager
    def advance(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("A Hymba cache cannot serve concurrent forwards")
        try:
            if self._incomplete:
                raise RuntimeError("Hymba cache contains an incomplete forward; start a fresh cache")
            try:
                yield
            except BaseException:
                self._incomplete = True
                raise
        finally:
            self._lock.release()

    def update_memory(self, index, key, value):
        if index in self.registers:
            prior_key, prior_value = self.registers[index]
            if not key.size(2):
                return prior_key, prior_value
            key = torch.cat((prior_key, key), dim=2)
            value = torch.cat((prior_value, value), dim=2)
        self.registers[index] = key, value
        return key, value


class _HymbaStep:
    def __init__(self, hidden, padding, position_ids, layout, memory, offset, cache):
        batch, length, width = hidden.shape
        device = hidden.device
        end = offset + length
        start = offset + layout.groups(offset) * layout.count
        physical_end = end + layout.groups(end) * layout.count
        timeline = torch.arange(start, physical_end, device=device)[None].expand(batch, -1)
        if position_ids is None:
            positions = timeline
        elif position_ids.ndim == 2 and position_ids.size(0) in (1, batch) and position_ids.size(1) == timeline.size(1):
            positions = position_ids.to(device).expand(batch, -1)
        else:
            raise ValueError("Hymba position_ids must include the inserted memory positions")

        text_slots = (layout.text_positions(offset, end, device) - start)[None].expand(batch, -1)
        memory_slots = (layout.memory_positions(offset, end, device) - start)[None].expand(batch, -1)
        mask = (
            torch.ones((batch, length), dtype=torch.bool, device=device)
            if padding is None else padding[:, -length:].to(device=device, dtype=torch.bool)
        )
        expanded, expanded_mask = hidden, mask
        reorder_padding = memory_slots.size(1) and padding is not None and not offset
        if memory_slots.size(1):
            expanded = hidden.new_empty(batch, timeline.size(1), width)
            expanded.scatter_(1, text_slots[..., None].expand(-1, -1, width), hidden)
            groups = memory_slots.size(1) // layout.count
            registers = memory if groups == 1 else memory.repeat(groups, 1)
            expanded.scatter_(1, memory_slots[..., None].expand(-1, -1, width), registers[None].expand(batch, -1, -1))
            expanded_mask = mask.new_ones(timeline.shape).scatter_(1, text_slots, mask)
        if reorder_padding:
            order = expanded_mask.to(torch.uint8).argsort(dim=1, stable=True)
            expanded = _gather_sequence(expanded, order)
            expanded_mask = expanded_mask.gather(1, order)
            positions = positions.gather(1, order)
            inverse = order.argsort(dim=1)
            text_slots, memory_slots = inverse.gather(1, text_slots), inverse.gather(1, memory_slots)

        self.gather_tokens = text_slots
        self.text_slots = text_slots.sort(dim=1, stable=True).values if reorder_padding else text_slots
        self.memory_slots = memory_slots
        self.hidden, self.positions = expanded, positions
        self.signal_mask = expanded_mask[..., None].to(hidden.dtype)
        self.timeline = timeline
        self.cache = cache
        self.paged = getattr(cache, "is_paged_dispatch_cache", False)
        self.end = end
        self.masks = {}
        if self.paged:
            self.text_positions = layout.text_positions(0, end, device)[None].expand(batch, -1)
            self.memory_positions = layout.memory_positions(0, end, device)[None].expand(batch, -1)
            self.padding = None
        else:
            self.text_positions = self.text_slots + start
            self.memory_positions = memory_slots + start
            self.padding = expanded_mask.gather(1, self.text_slots)
            if cache is not None and offset:
                self.text_positions = torch.cat((cache.text_positions, self.text_positions), dim=1)
                self.memory_positions = torch.cat((cache.memory_positions, self.memory_positions), dim=1)
                self.padding = torch.cat((cache.padding, self.padding), dim=1)
        self.memory_is_sink = None
        if layout.interval:
            self.memory_is_sink = torch.arange(self.memory_positions.size(1), device=device) % layout.count != 0

    def update_kv(self, index, key, value):
        text_key, text_value = key, value
        if self.memory_slots.size(1):
            text_key, text_value = (_gather_kv(x, self.text_slots) for x in (key, value))
        if self.cache is not None:
            text_key, text_value = self.cache.update(text_key, text_value, index)
        start = self.end - text_key.size(2)
        if not self.memory_positions.size(1):
            return text_key, text_value, start
        key, value = (_gather_kv(x, self.memory_slots) for x in (key, value))
        if self.paged:
            registers = []
            for slot, operand in enumerate((key, value)):
                name = ("hymba_memory", index, slot)
                append_stream(self.cache, name, operand.transpose(1, 2))
                registers.append(read_stream(self.cache, name).transpose(1, 2))
            key, value = registers
        elif self.cache is not None:
            key, value = self.cache.update_memory(index, key, value)
        return torch.cat((key, text_key), dim=2), torch.cat((value, text_value), dim=2), start

    def attention_mask(self, start, window):
        name = start, window
        if name not in self.masks:
            distance = self.timeline[..., None] - self.text_positions[:, None, start:]
            keep = distance >= 0
            if window is not None:
                keep = keep & (distance <= window)
            if self.padding is not None:
                keep = keep & self.padding[:, None, start:]
            if self.memory_positions.size(1):
                memory_distance = self.timeline[..., None] - self.memory_positions[:, None]
                registers = memory_distance >= 0
                if window is not None and self.memory_is_sink is not None:
                    registers = registers & ((memory_distance <= window) | self.memory_is_sink)
                keep = torch.cat((registers, keep), dim=-1)
            self.masks[name] = keep[:, None]
        return self.masks[name]

    def finish(self, hidden):
        if isinstance(self.cache, _HymbaCache):
            self.cache.text_positions = self.text_positions
            self.cache.memory_positions = self.memory_positions
            self.cache.padding = self.padding
        return _gather_sequence(hidden, self.gather_tokens)
