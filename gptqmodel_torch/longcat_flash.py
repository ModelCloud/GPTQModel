# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LongCat Flash paired MLA blocks and weighted identity routes."""

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView
from .deepseek import _GroupedExpertDecoder, _LatentAttention
from .deepseek_config import longcat_flash_config
from .llama import _MLP, _RMSNorm
from .mixtral import apply_experts


class _LongcatRouter(nn.Module):
    def __init__(self, width, count, top_k, scale, bias):
        super().__init__()
        self.top_k = top_k
        self.routed_scaling_factor = scale
        self.classifier = nn.Linear(width, count, bias=bias)
        self.register_buffer("e_score_correction_bias", torch.zeros(count))

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        bias = self.classifier.bias
        logits = F.linear(tokens.float(), self.classifier.weight.float(), None if bias is None else bias.float())
        return self.route(logits)

    def route(self, logits, *, sort_selected=False):
        scores = logits.softmax(-1)
        choices = scores + self.e_score_correction_bias
        indices = choices.topk(self.top_k, dim=-1, sorted=sort_selected).indices
        return logits, scores.gather(-1, indices) * self.routed_scaling_factor, indices


def identity_expert_output(tokens, weights, identity):
    coefficients = weights.masked_fill(~identity, 0).sum(-1, keepdim=True)
    return (tokens * coefficients).to(tokens.dtype)


class _LongcatMoE(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        count = config["n_routed_experts"]
        self.router = _LongcatRouter(
            config["hidden_size"], count + config["zero_expert_num"], config["experts_per_token"],
            config["routed_scaling_factor"], config["router_bias"],
        )
        expert_config = {**config, "intermediate_size": config["moe_intermediate_size"]}
        self.experts = nn.ModuleList(_MLP(expert_config, group) for _ in range(count))

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        _, weights, indices = self.router(hidden)
        routed = apply_experts(tokens, self.experts, indices, weights)
        identity = identity_expert_output(tokens, weights, indices >= len(self.experts))
        return (routed + identity).reshape_as(hidden)


class _LongcatAttention(_LatentAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        if config["mla_scale_q_lora"] and config["latent_projection"].query_rank is not None:
            self.query_lora_scale = (config["hidden_size"] / config["latent_projection"].query_rank) ** 0.5
        if config["mla_scale_kv_lora"]:
            self.kv_lora_scale = (config["hidden_size"] / config["latent_projection"].key_value_rank) ** 0.5


class _LongcatLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.mlp = _LongcatMoE(config, group)
        self.self_attn = nn.ModuleList(
            _LongcatAttention(config, 2 * index + i, heads, kv_heads, head_dim, group) for i in range(2)
        )
        self.mlps = nn.ModuleList(_MLP(config, group) for _ in range(2))
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = nn.ModuleList(_RMSNorm(width, eps) for _ in range(2))
        self.post_attention_layernorm = nn.ModuleList(_RMSNorm(width, eps) for _ in range(2))

    def forward(self, x, rotations, mask, cache):
        for i, attention in enumerate(self.self_attn):
            x = x + attention(self.input_layernorm[i](x), rotations, mask, cache)
            normalized = self.post_attention_layernorm[i](x)
            if i == 0:
                shortcut = self.mlp(normalized)
            x = x + self.mlps[i](normalized)
        return x + shortcut


class StandaloneLongcatFlash(_GroupedExpertDecoder):
    family = "longcat_flash"
    layer_class = _LongcatLayer
    layers_per_block = 2
    layer_repetitions = layers_per_block

    def __init__(self, config):
        super().__init__(longcat_flash_config(config))
        self.keep_in_fp32 = {"e_score_correction_bias"} | {
            f"model.layers.{i}.mlp.router.classifier.{name}"
            for i in range(len(self.model.layers)) for name in ("weight", "bias")
        }

    def normalize_checkpoint_index(self, index):
        causal = CheckpointIndexView({name: ref for name, ref in index.refs.items() if not name.startswith("model.mtp.")})
        return super().normalize_checkpoint_index(causal)
