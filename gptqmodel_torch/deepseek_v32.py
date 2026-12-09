# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek sparse attention with per-request cached index keys."""

import torch
from torch import nn

from .deepseek import StandaloneDeepseekV3, _DeepseekLayer, _LatentAttention
from .llama import _positive_int, packed_linear
from .nn import apply_rotary_prefix


class _Indexer(nn.Module):
    input_interleaved = False

    def __init__(self, config, group):
        super().__init__()
        width = config["hidden_size"]
        self.head_dim = config["index_head_dim"]
        self.heads = config["index_n_heads"]
        self.top_k = config["index_topk"]
        self.wq_b = packed_linear(config, config["q_lora_rank"], self.heads * self.head_dim, group, False)
        self.wk = packed_linear(config, width, self.head_dim, group, False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(width, self.heads, bias=False)

    def rotate(self, tensor, rotations):
        return apply_rotary_prefix(tensor, *rotations, input_interleaved=self.input_interleaved)

    def key(self, hidden, rotations):
        return self.rotate(self.k_norm(self.wk(hidden)).unsqueeze(1), rotations)

    def select(self, hidden, query_residual, rotations, keys, mask):
        query = self.wq_b(query_residual).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        query = self.rotate(query, rotations)
        dot = query.float() @ keys.float().transpose(-1, -2)
        weights = self.weights_proj(hidden.to(self.weights_proj.weight.dtype))
        scores = self.combine_scores(dot, weights)
        length, capacity = scores.shape[-2:]
        positions = torch.arange(capacity, device=hidden.device)
        causal = positions <= positions[-length:, None]
        allowed = causal if mask is None else (mask if mask.dtype == torch.bool else mask >= 0) & causal
        if allowed.ndim == 4:
            allowed = allowed.squeeze(1)
        values, indices = scores.masked_fill(~allowed, -torch.inf).topk(min(self.top_k, capacity), dim=-1)
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, values.isfinite())
        return hidden.new_zeros(selected.shape).masked_fill(~selected, torch.finfo(hidden.dtype).min).unsqueeze(1)

    def combine_scores(self, dot, weights):
        return (dot.relu() * weights.transpose(1, 2).unsqueeze(-1)).sum(1)


class _IndexedAttention(_LatentAttention):
    indexer_class = _Indexer

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.indexer = self.indexer_class(config, group)


class _IndexedLayer(_DeepseekLayer):
    attention_class = _IndexedAttention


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
