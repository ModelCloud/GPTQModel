# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded two-stage attention selection for Kolibri 1.1."""

import torch
from torch.nn import functional as F

from .attention import selected_gqa


_TILE_BYTES = 32 * 1024**2


def round_nvfp4(x):
    blocks = x.float().unflatten(-1, (-1, 16))
    scale = (blocks.abs().amax(dim=-1, keepdim=True) / 6).clamp(2**-9, 448)
    scale = scale.to(torch.float8_e4m3fn).float()
    values = blocks / scale
    levels = values.new_tensor((0, 0.5, 1, 1.5, 2, 3, 4, 6))
    boundaries = (levels[1:] + levels[:-1]) * 0.5
    magnitude = values.abs()
    codes = torch.bucketize(magnitude, boundaries)
    ties = magnitude == boundaries[codes.clamp_max(boundaries.numel() - 1)]
    codes = codes + (ties & codes.remainder(2).bool())
    rounded = (levels[codes].copysign(values) * scale).flatten(-2).to(x.dtype)
    return rounded


def _round_attention_operand(x):
    return x + (round_nvfp4(x) - x).detach()


def _rank(scores, valid, count):
    scores = scores.masked_fill(~valid, -torch.inf)
    order = scores.argsort(dim=-1, descending=True, stable=True)[..., :count]
    return order, valid.gather(-1, order)


class IndexedTimeline:
    """Map logical visible-token ranks to physical KV slots, once per forward."""

    def __init__(self, hidden, mask, cache):
        batch, length = hidden.shape[:2]
        offsets = [req.position for req in cache.requests] if getattr(cache, "is_paged_dispatch_cache", False) else [
            cache.get_seq_length() if cache is not None else 0
        ] * batch
        size = max(offsets) + length
        self.positions = torch.arange(size, device=hidden.device)
        queries = self.positions[:length] + self.positions.new_tensor(offsets)[:, None]
        self.key_slots = None
        self.counts = queries + 1
        if mask is not None and mask.ndim == 2:
            if mask.shape != (batch, size):
                raise ValueError("Kolibri indexed padding must cover all physical KV slots")
            valid = mask.bool()
            boundaries = F.pad(valid.cumsum(dim=-1), (1, 0))
            self.key_slots = torch.searchsorted(boundaries, self.positions.expand(batch, -1).contiguous(), right=True) - 1
            self.counts = boundaries.gather(-1, self.counts).masked_fill(~valid.gather(-1, queries), 0)
        elif mask is not None and not getattr(cache, "is_paged_dispatch_cache", False):
            raise ValueError("Kolibri indexed attention accepts a 2-D padding mask")

    def compact_keys(self, keys):
        if self.key_slots is None:
            return keys
        slots = self.key_slots.clamp_max(keys.size(1) - 1)
        return keys.gather(1, slots.unsqueeze(-1).expand_as(keys))

    def physical_indices(self, ranks):
        if self.key_slots is None:
            return ranks
        slots = self.key_slots[:, None, :].expand(-1, ranks.size(1), -1)
        return slots.gather(-1, ranks).clamp_max(self.positions.numel() - 1)


class KolibriIndex:
    def __init__(self, config, layer):
        self.make_pool = layer in config["index_layers"]
        self.heads = config["index_num_heads"]
        self.topk = config["index_topk"]
        self.pool_size = config["index_pool_size"]
        self.block = config["index_compression"]
        self.sinks = config["index_num_sink_tokens"]
        self.local = config["index_num_local_tokens"]
        self.budget = self.topk + self.sinks + self.local
        self.score_scale = config["head_dim"]**-0.5 / self.heads

    def _select_pool(self, query, summaries, groups, lengths):
        scores = (query @ summaries).relu_().sum(dim=-2).mul_(self.score_scale)
        scores.masked_fill_(groups >= lengths // self.block, 0)
        ordered, live = _rank(scores, groups < (lengths + self.block - 1) // self.block, self.pool_size // self.block)
        # Sorted block ids preserve token-order ties in the next selection stage.
        return ordered.masked_fill_(~live, groups.numel()).sort(dim=-1, stable=True).values.to(torch.int32)

    def _select_tokens(self, query, keys, available, lengths, pool):
        if pool is None:
            scores = (query @ keys.transpose(-1, -2).unsqueeze(1)).relu_().sum(dim=-2).mul_(self.score_scale)
            ranks = available.expand_as(scores)
        else:
            offsets = available[:self.block]
            ranks = (pool.long().unsqueeze(-1) * self.block + offsets).flatten(-2)
            rows = torch.arange(keys.size(0), device=keys.device)[:, None, None]
            candidates = keys[rows, ranks.clamp_max(keys.size(1) - 1)]
            scores = (query @ candidates.transpose(-1, -2)).relu_().sum(dim=-2).mul_(self.score_scale)
        live = (ranks >= self.sinks) & (ranks < lengths - self.local)
        choices, live = _rank(scores, live, self.topk)
        ranked = ranks.gather(-1, choices).masked_fill_(~live, keys.size(1))
        sinks = available[:self.sinks].expand(*ranked.shape[:-1], -1)
        local = lengths - self.local + available[:self.local]
        selected = torch.cat((sinks, ranked, local), dim=-1)
        return torch.where(lengths <= self.budget, available[:selected.size(-1)], selected)

    def __call__(self, query, key, value, timeline, pool):
        key_length = key.size(2)
        if timeline.positions.numel() != key_length:
            raise ValueError("Kolibri shared KV must cover the full indexed timeline")
        needs_ranking = key_length > self.budget
        make_pool = self.make_pool and key_length > self.pool_size
        key_ranks = timeline.positions
        slots_per_query = min(key_length, self.budget)
        batch, _, length, dim = query.shape
        score_elements = self.heads * key_length
        if make_pool or pool is not None:
            score_elements = max(self.heads * ((key_length + self.block - 1) // self.block), self.pool_size * dim)
        gather_bytes = slots_per_query * dim * key.size(1) * 16
        stride = max(1, _TILE_BYTES // (batch * max(gather_bytes, score_elements * 4)))
        output = torch.empty_like(query)
        with torch.no_grad():
            keys = timeline.compact_keys(key[:, 0]) if needs_ranking or make_pool else None
            if make_pool:
                grouped = F.pad(keys.float(), (0, 0, 0, (-key_length) % self.block))
                summaries = round_nvfp4(grouped.unflatten(1, (-1, self.block)).mean(dim=2))
                groups = key_ranks[:summaries.size(1)]
                summaries = summaries.transpose(-1, -2).unsqueeze(1)
                pool = torch.empty((batch, length, self.pool_size // self.block), device=key.device, dtype=torch.int32)
            if needs_ranking:
                keys = round_nvfp4(keys).float()
        for start in range(0, length, stride):
            rows = slice(start, start + stride)
            with torch.no_grad():
                lengths = timeline.counts[:, rows, None]
                ranks = key_ranks.expand(batch, lengths.size(1), -1)
                if needs_ranking or make_pool:
                    index_query = round_nvfp4(query[:, :self.heads, rows]).transpose(1, 2).float()
                    if make_pool:
                        pool[:, rows] = self._select_pool(index_query, summaries, groups, lengths)
                    if needs_ranking:
                        candidate_pool = None if pool is None else pool[:, rows]
                        ranks = self._select_tokens(index_query, keys, key_ranks, lengths, candidate_pool)
                active = (ranks >= 0) & (ranks < lengths)
                indices = timeline.physical_indices(ranks.clamp(0, key_length - 1))
            output[:, :, rows] = selected_gqa(
                query[:, :, rows], key, value, indices[:, None], active[:, None], transform=_round_attention_operand,
            )
        return output, pool
