# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Sparse experts for the standalone LFM2 convolution and attention decoder."""

import re

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView
from .lfm2 import StandaloneLfm2, _Lfm2Block
from .llama import _W1W3W2MLP, _positive_float, _positive_int
from .mixtral import apply_experts, normalize_expert_index


CHECKPOINT_EXPERT_NAMES = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
RUNTIME_EXPERT_NAMES = {checkpoint: runtime for runtime, checkpoint in CHECKPOINT_EXPERT_NAMES.items()}
_EXPERT_PROJECTION = re.compile(r"(.*\.feed_forward\.experts\.\d+\.)(gate_proj|up_proj|down_proj|w1|w3|w2)(\..*)")


def map_expert_projection(name, names):
    """Translate routed expert leaves while preserving the dense feed-forward keys."""
    match = _EXPERT_PROJECTION.fullmatch(name)
    return f"{match[1]}{names.get(match[2], match[2])}{match[3]}" if match else name


class _Lfm2Experts(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        count = config["num_experts"]
        self.top_k = config["num_experts_per_tok"]
        self.normalize = config["norm_topk_prob"]
        self.factor = config["routed_scaling_factor"]
        self.gate = nn.Linear(config["hidden_size"], count, bias=False)
        self.register_buffer("expert_bias", torch.zeros(count) if config["use_expert_bias"] else None)
        expert_config = {**config, "intermediate_size": config["moe_intermediate_size"]}
        self.experts = nn.ModuleList(_W1W3W2MLP(expert_config, group) for _ in range(count))

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights = F.linear(tokens.float(), self.gate.weight.float()).sigmoid()
        scores = weights if self.expert_bias is None else weights + self.expert_bias
        selected = scores.topk(self.top_k, dim=-1).indices
        weights = weights.gather(-1, selected)
        if self.normalize:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)
        return apply_experts(tokens, self.experts, selected, (weights * self.factor).to(tokens.dtype)).reshape_as(hidden)


class _Lfm2MoeBlock(_Lfm2Block):
    def make_feed_forward(self, config, index, group):
        if index < config["num_dense_layers"]:
            return super().make_feed_forward(config, index, group)
        return _Lfm2Experts(config, group)


class StandaloneLfm2Moe(StandaloneLfm2):
    family = "lfm2_moe"
    layer_class = _Lfm2MoeBlock
    keep_in_fp32 = ("expert_bias",)

    def __init__(self, config):
        config = {
            "block_auto_adjust_ff_dim": False,
            "num_dense_layers": 2,
            "num_experts": 32,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 1792,
            "use_expert_bias": True,
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.0,
            **config,
        }
        count = _positive_int(config["num_experts"], "num_experts")
        top_k = _positive_int(config["num_experts_per_tok"], "num_experts_per_tok")
        layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        dense_layers = config["num_dense_layers"]
        if top_k > count or type(dense_layers) is not int or not 0 <= dense_layers <= layers:
            raise ValueError("Invalid LFM2 expert count or dense layer prefix")
        if type(config["use_expert_bias"]) is not bool or type(config["norm_topk_prob"]) is not bool:
            raise ValueError("LFM2 expert bias and probability normalization must be booleans")
        _positive_int(config["moe_intermediate_size"], "moe_intermediate_size")
        _positive_float(config["routed_scaling_factor"], "routed_scaling_factor")
        super().__init__(config)

    def normalize_checkpoint_index(self, index):
        config = self.config
        index = normalize_expert_index(
            index, config["num_experts"], config["hidden_size"], config["moe_intermediate_size"],
            "LFM2", module="feed_forward",
        )
        refs = {}
        for name, ref in index.refs.items():
            name = map_expert_projection(name, CHECKPOINT_EXPERT_NAMES)
            if name in refs:
                raise ValueError(f"Conflicting LFM2 checkpoint aliases for {name}")
            refs[name] = ref
        return CheckpointIndexView(refs)
