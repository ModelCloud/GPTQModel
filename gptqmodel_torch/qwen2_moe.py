# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Qwen2 MoE with an independently gated shared expert."""

from torch import nn

from .llama import _MLP
from .mixtral import SparseExpertMLP
from .qwen3_moe import StandaloneQwen3Moe, _Qwen3MoeLayer
from .qwen_config import qwen2_moe_config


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
        super().__init__(qwen2_moe_config(config))
