# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Sparse experts for the standalone LFM2 convolution and attention decoder."""

import pcre
import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys
from .lfm2 import StandaloneLfm2, _Lfm2Block, normalize_lfm2_mlp_index
from .lfm_config import lfm2_moe_config
from .llama import _MLP
from .mixtral import apply_experts, normalize_expert_index


CHECKPOINT_EXPERT_NAMES = {
    "gate": "w1", "up": "w3", "down": "w2",
    "gate_proj": "w1", "up_proj": "w3", "down_proj": "w2",
}
RUNTIME_EXPERT_NAMES = {"w1": "gate", "w3": "up", "w2": "down"}
_EXPERT_PROJECTION = pcre.compile(
    r"(.*\.(?:feed_forward|mlp)\.experts\.\d+\.)"
    r"(gate_proj|up_proj|down_proj|gate|up|down|w1|w3|w2)(\..*)"
)


def map_expert_projection(name, names):
    """Translate routed expert leaves while preserving the dense feed-forward keys."""
    match = _EXPERT_PROJECTION.fullmatch(name)
    return f"{match[1]}{names.get(match[2], match[2])}{match[3]}" if match else name


class _Lfm2Experts(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        count = config["experts"]
        self.top_k = config["experts_per_token"]
        self.normalize = config["norm_topk_prob"]
        self.factor = config["routed_scaling_factor"]
        self.gate = nn.Linear(config["hidden_size"], count, bias=False)
        self.register_buffer("expert_bias", torch.zeros(count) if config["use_expert_bias"] else None)
        expert_config = {**config, "intermediate_size": config["moe_intermediate_size"]}
        self.experts = nn.ModuleList(_MLP(expert_config, group) for _ in range(count))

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
        if index < config["dense_layers"]:
            return super().make_feed_forward(config, index, group)
        return _Lfm2Experts(config, group)


class StandaloneLfm2Moe(StandaloneLfm2):
    family = "lfm2_moe"
    layer_class = _Lfm2MoeBlock
    keep_in_fp32 = ("expert_bias",)

    def __init__(self, config):
        super().__init__(lfm2_moe_config(config))

    def normalize_checkpoint_index(self, index):
        config = self.config
        # The vendored port writes the canonical `mlp` container and the fused
        # `gate_up_proj`/`down` expert bank plus a `router`; accept both that
        # and the released `feed_forward`/`w1`/`w2`/`w3` spellings.
        index = rename_checkpoint_keys(
            index,
            lambda key: key.replace(".feed_forward.", ".mlp.").replace(".mlp.router.", ".mlp.gate."),
            "LFM2",
        )
        index = normalize_lfm2_mlp_index(index)
        index = normalize_expert_index(
            index, config["experts"], config["hidden_size"], config["moe_intermediate_size"],
            "LFM2", module="mlp",
        )
        refs = {}
        for name, ref in index.refs.items():
            name = map_expert_projection(name, RUNTIME_EXPERT_NAMES)
            if name in refs:
                raise ValueError(f"Conflicting LFM2 checkpoint aliases for {name}")
            refs[name] = ref
        return CheckpointIndexView(refs)
