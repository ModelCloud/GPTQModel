# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Flint's mixed-window, sink-aware decoder."""

import torch
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_keys
from .deepseek import _DeepseekLayer
from .deepseek_config import flint_config
from .gpt_oss import _GptOssAttention
from .llama import _MLP, _StandaloneDecoder
from .mixtral import SparseExpertMLP, apply_experts, normalize_expert_index, select_expert_scores


class _FlintAttention(_GptOssAttention):
    score_dtype = torch.float32

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.use_rope = config["layer_types"][index] == "sliding_attention"

    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k, rotations if self.use_rope else None)


class _FlintMoE(SparseExpertMLP):
    def __init__(self, config, group):
        super().__init__(
            dict(config, num_local_experts=config["num_experts"], intermediate_size=config["moe_intermediate_size"]),
            group, renormalize=config["norm_topk_prob"],
        )
        width = config["shared_expert_intermediate_size"]
        self.shared_expert = _MLP(dict(config, intermediate_size=width), group) if width else None

    def router_logits(self, tokens):
        return F.linear(tokens.float(), self.gate.weight.float())

    def route(self, logits):
        return select_expert_scores(logits.sigmoid(), None, self.top_k, normalize=self.renormalize)

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights, experts = self.route(self.router_logits(tokens))
        output = apply_experts(tokens, self.experts, experts, weights).reshape_as(hidden)
        return output if self.shared_expert is None else output + self.shared_expert(hidden)


class _FlintLayer(_DeepseekLayer):
    attention_class = _FlintAttention
    routed_mlp_class = _FlintMoE


class StandaloneFlint(_StandaloneDecoder):
    family = "flint"
    layer_class = _FlintLayer

    def __init__(self, config):
        super().__init__(flint_config(config))
        self.keep_in_fp32 = {"sinks"} | {
            f"model.layers.{i}.mlp.gate.weight" for i, layer in enumerate(self.model.layers)
            if isinstance(layer.mlp, _FlintMoE)
        }

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_keys(
            index, lambda name: name.replace(".self_attn.softmax_offset", ".self_attn.sinks")
            if name.endswith(".self_attn.softmax_offset") else name, "Flint",
        )
        config = self.config
        return normalize_expert_index(
            index, config["num_experts"], config["hidden_size"], config["moe_intermediate_size"], "Flint",
        )
