# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Qwen2 MoE with an independently gated shared expert."""

from torch import nn

from .llama import _MLP, _positive_int
from .mixtral import SparseExpertMLP
from .qwen3_moe import StandaloneQwen3Moe, _Qwen3MoeLayer


class _SharedExpertMLP(SparseExpertMLP):
    def __init__(self, config, group, *, renormalize, stable_routing=True):
        super().__init__(config, group, renormalize=renormalize, stable_routing=stable_routing)
        self.shared_expert = _MLP(dict(config, intermediate_size=config["shared_expert_intermediate_size"]), group)
        self.shared_expert_gate = nn.Linear(config["hidden_size"], 1, bias=False)

    def forward(self, hidden):
        routed = super().forward(hidden)
        return routed + self.shared_expert_gate(hidden).sigmoid() * self.shared_expert(hidden)


class _Qwen2MoeLayer(_Qwen3MoeLayer):
    sparse_mlp_class = _SharedExpertMLP


class StandaloneQwen2Moe(StandaloneQwen3Moe):
    family = "qwen2_moe"
    layer_class = _Qwen2MoeLayer

    def __init__(self, config):
        config = config.copy()
        config.setdefault("num_experts", 60)
        config.setdefault("num_experts_per_tok", 4)
        config.setdefault("moe_intermediate_size", 1408)
        config.setdefault("num_key_value_heads", 16)
        _positive_int(config.setdefault("shared_expert_intermediate_size", 5632), "shared_expert_intermediate_size")
        if config.get("layer_types") is None:
            limit = config.get("max_window_layers", 28)
            if type(limit) is not int or limit < 0:
                raise ValueError("max_window_layers must be a nonnegative integer")
            config["layer_types"] = [
                "sliding_attention"
                if config.get("use_sliding_window") and i % 2 == 0 and i < limit
                else "full_attention"
                for i in range(config["num_hidden_layers"])
            ]
        super().__init__(config)
