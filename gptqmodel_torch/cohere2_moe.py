# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Cohere2-MoE with parallel residuals and optional dense prefix layers."""

import torch
from torch import nn

from .cohere import _Layer, _LayerNorm
from .cohere2 import StandaloneCohere2, _Cohere2Attention
from .cohere_config import cohere2_moe_config
from .llama import _MLP, _RMSNorm
from .mixtral import SparseExpertMLP, apply_experts, normalize_expert_index


class _SparseMLP(SparseExpertMLP):
    def __init__(self, config, group):
        super().__init__(
            {**config, "num_local_experts": config["num_experts"]}, group, renormalize=config["norm_topk_prob"]
        )
        self.selection = config["expert_selection_fn"]
        self.average = config["shared_expert_combination_strategy"] == "average"
        width = config["num_shared_experts"] * config["intermediate_size"]
        self.shared_experts = _MLP({**config, "intermediate_size": width}, group) if width else None

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        logits = self.gate(tokens)
        if self.selection == "softmax":
            scores, ids = logits.topk(self.top_k, dim=-1)
            weights = scores.softmax(-1, dtype=torch.float32)
        else:
            weights, ids = logits.float().sigmoid().topk(self.top_k, dim=-1)
            if self.renormalize:
                weights = weights / weights.sum(-1, keepdim=True)
        result = apply_experts(tokens, self.experts, ids, weights.to(tokens.dtype))
        if self.shared_experts is not None:
            result = result + self.shared_experts(tokens)
            if self.average:
                result = result * 0.5
        return result.reshape_as(hidden)


class _MoeLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.self_attn = _Cohere2Attention(config, index, heads, kv_heads, head_dim, group)
        if config["mlp_layer_types"][index] == "dense":
            self.self_attn.use_rope = True
            self.mlp = _MLP({**config, "intermediate_size": config["prefix_dense_intermediate_size"]}, group)
        else:
            self.mlp = _SparseMLP(config, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = (
            _LayerNorm(width, config["layer_norm_eps"]) if eps is None else _RMSNorm(width, eps)
        )


class StandaloneCohere2Moe(StandaloneCohere2):
    family = "cohere2_moe"
    layer_class = _MoeLayer

    def __init__(self, config):
        config = cohere2_moe_config(config)
        super().__init__(config)
        if config["rms_norm_eps"] is not None:
            self.model.norm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index,
            self.config["num_experts"],
            self.config["hidden_size"],
            self.config["intermediate_size"],
            "Cohere2-MoE",
        )
