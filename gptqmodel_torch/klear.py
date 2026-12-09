# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Klear with corrected sigmoid routing and two-branch expert mixing."""

import torch
from torch import nn
from torch.nn import functional as F

from .llama import _MLP
from .mixtral import SparseExpertMLP, biased_sigmoid_route
from .qwen3_moe import StandaloneQwen3Moe, _Qwen3MoeLayer


class _KlearExperts(SparseExpertMLP):
    def __init__(self, config, group, *, renormalize):
        super().__init__(config, group, renormalize=renormalize)
        shared_width = config["n_shared_experts"] * config["intermediate_size"]
        self.shared_experts = _MLP(dict(config, intermediate_size=shared_width), group if shared_width else None)
        self.coefficient = nn.Linear(config["hidden_size"], 2)
        self.register_buffer("expert_bias", torch.zeros(len(self.experts), dtype=torch.float32))

    def router_logits(self, tokens):
        return F.linear(tokens.float(), self.gate.weight.float())

    def route(self, logits):
        return biased_sigmoid_route(logits, self.expert_bias, self.top_k, normalize=self.renormalize)

    def forward(self, hidden):
        routed = super().forward(hidden)
        mix = self.coefficient(hidden).softmax(dim=-1)
        return routed * mix[..., :1] + self.shared_experts(hidden) * mix[..., 1:]


class _KlearLayer(_Qwen3MoeLayer):
    sparse_mlp_class = _KlearExperts


class StandaloneKlear(StandaloneQwen3Moe):
    family = "klear"
    layer_class = _KlearLayer
    keep_in_fp32 = ("expert_bias",)

    def __init__(self, config):
        shared = config.get("n_shared_experts", 1)
        if type(shared) is not int or shared < 0:
            raise ValueError("n_shared_experts must be a nonnegative integer")
        super().__init__({"norm_topk_prob": True, **config, "n_shared_experts": shared})
