# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LongCat Flash paired MLA blocks and weighted identity routes."""

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView
from .deepseek import _GroupedExpertDecoder, _LatentAttention
from .llama import _MLP, _positive_int, _RMSNorm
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
            config["hidden_size"], count + config["zero_expert_num"], config["num_experts_per_tok"],
            config["routed_scaling_factor"], config.get("router_bias", False),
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
        if config.get("mla_scale_q_lora", True) and config["q_lora_rank"] is not None:
            self.query_lora_scale = (config["hidden_size"] / config["q_lora_rank"]) ** 0.5
        if config.get("mla_scale_kv_lora", True):
            self.kv_lora_scale = (config["hidden_size"] / config["kv_lora_rank"]) ** 0.5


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
    layer_repetitions = 2

    def __init__(self, config):
        settings = {
            "num_layers": 28, "ffn_hidden_size": 12288, "expert_ffn_hidden_size": 2048,
            "n_routed_experts": 512, "zero_expert_num": 256, "moe_topk": 12, "routed_scaling_factor": 6.0,
            "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_rope_head_dim": 64, "qk_nope_head_dim": 128,
            "v_head_dim": 128, "rms_norm_eps": 1e-5, "rope_theta": 1e7, **config,
        }
        if settings.get("attention_method", "MLA") != "MLA" or settings.get("sliding_window") is not None:
            raise ValueError("LongCat Flash requires full causal MLA")
        if settings.get("zero_expert_type", "identity") != "identity":
            raise ValueError("LongCat Flash requires identity skip experts")
        if settings.get("architectures") == ["LongcatCausalLM"]:
            settings["architectures"] = ["LongcatFlashForCausalLM"]
        settings["num_hidden_layers"] = _positive_int(settings["num_layers"], "num_layers")
        settings["head_dim"] = settings["qk_rope_head_dim"]
        settings["intermediate_size"] = settings["ffn_hidden_size"]
        settings["moe_intermediate_size"] = _positive_int(settings["expert_ffn_hidden_size"], "expert_ffn_hidden_size")
        routed = _positive_int(settings["n_routed_experts"], "n_routed_experts")
        skip = settings["zero_expert_num"] or 0
        if type(skip) is not int or skip < 0:
            raise ValueError("LongCat Flash zero_expert_num must be a nonnegative integer")
        settings["zero_expert_num"] = skip
        top_k = _positive_int(settings["moe_topk"], "moe_topk")
        if top_k > routed + skip:
            raise ValueError("LongCat Flash moe_topk exceeds its learned and identity routes")
        settings["num_experts_per_tok"] = top_k
        rope = settings.get("rope_parameters") or settings.get("rope_scaling")
        if isinstance(rope, dict) and rope.get("rope_type", rope.get("type")) == "deepseek_yarn":
            settings["rope_parameters"] = {
                key: "yarn" if key in ("rope_type", "type") and value == "deepseek_yarn" else value
                for key, value in rope.items()
            }
        super().__init__(settings)
        self.layer_windows *= self.layer_repetitions
        self.keep_in_fp32 = {"e_score_correction_bias"} | {
            f"model.layers.{i}.mlp.router.classifier.{name}"
            for i in range(len(self.model.layers)) for name in ("weight", "bias")
        }

    def run_layers(self, x, input_ids, rotations, masks, cache):
        for layer in self.model.layers:
            x = layer(x, rotations, masks[None], cache)
        return x

    def normalize_checkpoint_index(self, index):
        causal = CheckpointIndexView({name: ref for name, ref in index.refs.items() if not name.startswith("model.mtp.")})
        return super().normalize_checkpoint_index(causal)
