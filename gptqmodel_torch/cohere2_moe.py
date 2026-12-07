# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Cohere2-MoE with parallel residuals and optional dense prefix layers."""

import torch
from torch import nn

from .cohere import _Layer, _LayerNorm
from .cohere2 import StandaloneCohere2, _Cohere2Attention
from .llama import _MLP, _positive_int, _RMSNorm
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
        width, eps = config["hidden_size"], config.get("rms_norm_eps")
        self.input_layernorm = (
            _LayerNorm(width, config.get("layer_norm_eps", 1e-5)) if eps is None else _RMSNorm(width, eps)
        )


class StandaloneCohere2Moe(StandaloneCohere2):
    family = "cohere2_moe"
    layer_class = _MoeLayer

    def __init__(self, config):
        config = dict(config)
        count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        prefix = config.get("first_k_dense_replace", 0)
        if type(prefix) is not int or not 0 <= prefix <= count:
            raise ValueError("first_k_dense_replace must be a valid layer count")
        if config.get("mlp_layer_types") is None:
            config["mlp_layer_types"] = ["dense"] * prefix + ["sparse"] * (count - prefix)
        kinds = config["mlp_layer_types"]
        if (
            not isinstance(kinds, list)
            or len(kinds) != count
            or any(kind not in ("sparse", "dense") for kind in kinds)
        ):
            raise ValueError("mlp_layer_types must declare dense or sparse for every layer")
        if config.get("layer_types") is None:
            patterns = (
                (prefix, "prefix_dense_sliding_window_pattern", 1),
                (count - prefix, "sliding_window_pattern", 4),
            )
            config["layer_types"] = []
            for length, key, default in patterns:
                pattern = _positive_int(config.get(key, default), key)
                config["layer_types"].extend(
                    "sliding_attention" if (i + 1) % pattern else "full_attention" for i in range(length)
                )
        if config.get("prefix_dense_intermediate_size") is None:
            config["prefix_dense_intermediate_size"] = config["intermediate_size"]
        _positive_int(config["prefix_dense_intermediate_size"], "prefix_dense_intermediate_size")
        config.setdefault("head_dim", 128)
        experts = _positive_int(config.setdefault("num_experts", 8), "num_experts")
        if _positive_int(config.setdefault("num_experts_per_tok", 2), "num_experts_per_tok") > experts:
            raise ValueError("num_experts_per_tok exceeds num_experts")
        if type(config.setdefault("num_shared_experts", 0)) is not int or config["num_shared_experts"] < 0:
            raise ValueError("num_shared_experts must be a nonnegative integer")
        if config.setdefault("shared_expert_combination_strategy", "average") not in ("average", "sum"):
            raise ValueError("Unsupported shared_expert_combination_strategy")
        if config.setdefault("expert_selection_fn", "softmax") not in ("softmax", "sigmoid"):
            raise ValueError("Unsupported expert_selection_fn")
        if type(config.setdefault("norm_topk_prob", True)) is not bool:
            raise ValueError("norm_topk_prob must be a boolean")
        super().__init__(config)
        if config.get("rms_norm_eps") is not None:
            self.model.norm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index,
            self.config["num_experts"],
            self.config["hidden_size"],
            self.config["intermediate_size"],
            "Cohere2-MoE",
        )
