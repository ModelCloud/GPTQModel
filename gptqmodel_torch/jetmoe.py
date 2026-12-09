# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""JetMoE text decoding with separate routed attention and feed-forward banks."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import split_heads
from .checkpoint import CheckpointIndexView, split_checkpoint_rows
from .grouped_expert_config import jetmoe_config
from .grouped_expert_config import normalize_jetmoe_config as normalize_jetmoe_config
from .llama import _Layer, _rotate, _StandaloneDecoder, packed_linear
from .mixtral import iter_expert_routes, select_expert_scores


class _ExpertProjection(nn.Module):
    def __init__(self, config, group, inputs, outputs):
        super().__init__()
        self.linear = packed_linear(config, inputs, outputs, group, False)

    def forward(self, x):
        return self.linear(x)


class _ExpertBank(nn.ModuleList):
    def __init__(self, config, group, inputs, outputs):
        super().__init__(
            _ExpertProjection(config, group, inputs, outputs) for _ in range(config["num_local_experts"])
        )
        self.inputs = inputs
        self.outputs = outputs

    def project(self, features, indices):
        mapped = features.new_zeros((*indices.shape, self.outputs))
        for expert, rows, slots in iter_expert_routes(self, indices):
            tokens = features[rows] if features.ndim == 2 else features[rows, slots]
            mapped[rows, slots] = expert(tokens)
        return mapped


class _Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.Linear(config["hidden_size"], config["num_local_experts"], bias=False)
        self.top_k = config["num_experts_per_tok"]

    def forward(self, tokens):
        logits = self.layer(tokens).float()
        scores, indices = select_expert_scores(logits, None, self.top_k, normalize=False)
        return indices, scores.softmax(-1).to(tokens.dtype)


class _ExpertPair(nn.Module):
    def __init__(self, config, group, mapped_width, reduced_width):
        super().__init__()
        width = config["hidden_size"]
        self.input_linear = _ExpertBank(config, group, width, mapped_width)
        self.output_linear = _ExpertBank(config, group, reduced_width, width)
        self.router = _Router(config)
        self.bias = nn.Parameter(torch.zeros(width))

    def combine(self, features, indices, weights):
        projected = self.output_linear.project(features, indices)
        return (projected * weights[..., None]).sum(1) + self.bias


class _JetMoeMLP(_ExpertPair):
    def __init__(self, config, group):
        inner = config["intermediate_size"]
        super().__init__(config, group, 2 * inner, inner)

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        indices, weights = self.router(tokens)
        gate, up = self.input_linear.project(tokens, indices).chunk(2, dim=-1)
        return self.combine(F.silu(gate) * up, indices, weights).reshape_as(hidden)


class _JetMoeAttention(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        width = kv_heads * head_dim
        self.index = index
        self.head_dim = head_dim
        self.top_k = heads // kv_heads
        self.experts = _ExpertPair(config, group, width, width)
        self.kv_proj = packed_linear(config, config["hidden_size"], 2 * width, group, False)

    def forward(self, x, rotations, mask, cache):
        batch, length, _ = x.shape
        pair = self.experts
        tokens = x.flatten(0, 1)
        indices, weights = pair.router(tokens)
        queries = pair.input_linear.project(tokens, indices).reshape(batch, length, -1)
        q, k, v = (
            split_heads(projection, self.head_dim).transpose(1, 2)
            for projection in (queries, *self.kv_proj(x).chunk(2, dim=-1))
        )
        q, k = _rotate(q, *rotations), _rotate(k, *rotations)
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        # Each route slot owns a full KV head group in the query layout.
        mixed = F.scaled_dot_product_attention(
            q, k.repeat(1, self.top_k, 1, 1), v.repeat(1, self.top_k, 1, 1),
            attn_mask=mask, is_causal=mask is None and length > 1,
        )
        values = mixed.transpose(1, 2).reshape(batch * length, self.top_k, -1)
        return pair.combine(values, indices, weights).reshape_as(x)


class _JetMoeLayer(_Layer):
    attention_name = "self_attention"
    attention_class = _JetMoeAttention
    mlp_class = _JetMoeMLP


class StandaloneJetMoe(_StandaloneDecoder):
    """Packed JetMoE text with token-specific attention and MLP experts."""

    family = "jetmoe"
    layer_class = _JetMoeLayer

    def __init__(self, config):
        super().__init__(jetmoe_config(config))

    def normalize_checkpoint_index(self, index):
        refs = index.refs.copy()
        for i, layer in enumerate(self.model.layers):
            root = f"model.layers.{i}."
            for name, pair in (("self_attention.experts", layer.self_attention.experts), ("mlp", layer.mlp)):
                for bank_name in ("input_linear", "output_linear"):
                    bank = getattr(pair, bank_name)
                    prefix = root + name + "." + bank_name
                    targets = [(f"{prefix}.{expert}.linear.weight", 1) for expert in range(len(bank))]
                    split_checkpoint_rows(
                        refs, prefix + ".weight", targets, (bank.outputs, bank.inputs), drop_row_axis=True,
                    )
        return CheckpointIndexView(refs) if refs.keys() != index.refs.keys() else index
