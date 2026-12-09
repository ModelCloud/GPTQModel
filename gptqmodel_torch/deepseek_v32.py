# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek sparse attention with per-request cached index keys."""

from dataclasses import dataclass

import torch
from torch import nn

from .deepseek import StandaloneDeepseekV3, _DeepseekLayer, _fp32_router_keys, _LatentAttention
from .llama import _positive_int, packed_linear
from .mla import scaled_index_scores
from .nn import apply_rotary_prefix


@dataclass
class _IndexSelection:
    """Token indices from the preceding full indexer in this forward call."""

    indices: torch.Tensor | None = None


class _Indexer(nn.Module):
    input_interleaved = False
    pack_projections = True
    stable_selection = False
    score_elements = None

    def __init__(self, config, group):
        super().__init__()
        width = config["hidden_size"]
        self.head_dim = config["index_head_dim"]
        self.heads = config["index_n_heads"]
        self.top_k = config["index_topk"]
        group = group if self.pack_projections else None
        self.wq_b = packed_linear(config, config["q_lora_rank"], self.heads * self.head_dim, group, False)
        self.wk = packed_linear(config, width, self.head_dim, group, False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(width, self.heads, bias=False)

    def rotate(self, tensor, rotations):
        return apply_rotary_prefix(tensor, *rotations, input_interleaved=self.input_interleaved)

    def key(self, hidden, rotations):
        return self.rotate(self.k_norm(self.wk(hidden)).unsqueeze(1), rotations)

    def mask_scores(self, scores, mask, causal):
        if mask is None:
            return scores.masked_fill(~causal, -torch.inf)
        allowed = (mask if mask.dtype == torch.bool else mask >= 0) & causal
        if allowed.ndim == 4:
            allowed = allowed.squeeze(1)
        return scores.masked_fill(~allowed, -torch.inf)

    def select_indices(self, hidden, query_residual, rotations, keys, mask):
        query = self.wq_b(query_residual).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        query = self.rotate(query, rotations).float()
        keys = keys.float().transpose(-1, -2)
        weights = self.weights_proj(hidden.to(self.weights_proj.weight.dtype))
        length, capacity = query.size(-2), keys.size(-1)
        stride = length if self.score_elements is None else max(
            1, self.score_elements // (query.size(0) * self.heads * capacity)
        )
        count = min(self.top_k, capacity)
        positions = torch.arange(capacity, device=hidden.device)
        results = []
        for start in range(0, length, stride):
            stop = min(length, start + stride)
            causal = positions <= positions[capacity - length + start:capacity - length + stop, None]
            part = mask[..., start:stop, :] if mask is not None and mask.size(-2) > 1 else mask
            scores = self.combine_scores(query[..., start:stop, :] @ keys, weights[:, start:stop])
            scores = self.mask_scores(scores, part, causal)
            if self.stable_selection:
                indices = scores.argsort(dim=-1, descending=True, stable=True)[..., :count]
                values = scores.gather(-1, indices)
            else:
                values, indices = scores.topk(count, dim=-1)
            results.append(indices.masked_fill_(~values.isfinite(), capacity))
        return results[0] if len(results) == 1 else torch.cat(results, dim=-2)

    def combine_scores(self, dot, weights):
        return (dot.relu() * weights.transpose(1, 2).unsqueeze(-1)).sum(1)


class _ScaledIndexer(_Indexer):
    def combine_scores(self, dot, weights):
        return scaled_index_scores(dot, weights, self.head_dim)


def _fp32_indexed_router_keys(model):
    return _fp32_router_keys(model) | {
        f"model.layers.{index}.self_attn.indexer.weights_proj.weight"
        for index, layer in enumerate(model.model.layers) if layer.self_attn.indexer is not None
    }


class _IndexedAttention(_LatentAttention):
    indexer_class = _Indexer
    indexed_attention = True

    def __init__(self, config, index, heads, kv_heads, head_dim, group, *, full_indexer=True):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.indexer = self.indexer_class(config, group) if full_indexer else None

    def _indexed_cache(self, x, query_residual, rotations, latent, kr, mask, cache, index_selection):
        if self.indexer is not None:
            kr = torch.cat((kr, self.indexer.key(x, rotations)), dim=-1)
        latent, kr, mask = super()._cache_and_select(x, query_residual, rotations, latent, kr, mask, cache, index_selection)
        if self.indexer is None:
            if index_selection is None or index_selection.indices is None:
                raise ValueError("Shared sparse attention requires selections from a preceding indexer")
            indices = index_selection.indices
        else:
            kr, keys = kr.split((self.rope_width, self.indexer.head_dim), dim=-1)
            indices = self.indexer.select_indices(x, query_residual, rotations, keys, mask)
            if index_selection is not None:
                index_selection.indices = indices.int()
        return latent, kr, indices

    @staticmethod
    def _selection_mask(x, indices, capacity):
        # Unavailable entries target a sentinel column beyond the cached keys.
        selected = x.new_zeros((*indices.shape[:-1], capacity + 1), dtype=torch.bool)
        selected.scatter_(-1, indices.long(), True)
        return selected[..., :capacity].unsqueeze(1)

    def _cache_and_select(self, x, query_residual, rotations, latent, kr, mask, cache, index_selection):
        latent, kr, indices = self._indexed_cache(x, query_residual, rotations, latent, kr, mask, cache, index_selection)
        selected = self._selection_mask(x, indices, kr.size(-2))
        mask = x.new_zeros(selected.shape).masked_fill_(~selected, torch.finfo(x.dtype).min)
        return latent, kr, mask


class _IndexedLayer(_DeepseekLayer):
    attention_class = _IndexedAttention


def _indexer_schedule(config, count, family):
    schedule = config.get("indexer_types")
    if schedule is None:
        schedule = config.get("index_topk_pattern")
        if isinstance(schedule, str):
            kinds = {"F": "full", "S": "shared"}
            schedule = tuple(kinds.get(kind) for kind in schedule)
    if schedule is None:
        frequency = _positive_int(config.get("index_topk_freq", 1), "index_topk_freq")
        offset = _positive_int(config.get("index_skip_topk_offset", 2), "index_skip_topk_offset")
        schedule = tuple(
            "full" if max(index - offset + 1, 0) % frequency == 0 else "shared" for index in range(count)
        )
    if (
        not isinstance(schedule, (list, tuple)) or len(schedule) != count
        or schedule[0] != "full" or any(kind not in ("full", "shared") for kind in schedule)
    ):
        raise ValueError(f"{family} sparse MLA requires one full or shared indexer mode per layer, starting with a full indexer")
    return tuple(schedule)


class StandaloneDeepseekV32(StandaloneDeepseekV3):
    family = "deepseek_v32"
    layer_class = _IndexedLayer

    def __init__(self, config):
        config = {"index_n_heads": 64, "index_head_dim": 128, "index_topk": 2048, **config}
        for name in ("index_topk", "index_head_dim", "index_n_heads"):
            _positive_int(config[name], name)
        if config.get("q_lora_rank", 1536) is None or config["index_head_dim"] < config.get("qk_rope_head_dim", 64):
            raise ValueError(
                "DeepSeek DSA requires latent queries and an index head at least as wide as the rotary slice"
            )
        super().__init__(config)

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, use_cache=False, inputs_embeds=None
    ):
        if attention_mask is not None and isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
            length = input_ids.size(1) if input_ids is not None else inputs_embeds.size(1)
            live = attention_mask.bool()
            attention_mask = live[:, None, None, :] & live[:, None, -length:, None]
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            inputs_embeds=inputs_embeds,
        )
