# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed AFMoE with sliding rotary attention and shared and routed experts."""

import math

import torch
from torch import nn

from .llama import (
    _MLP,
    _Attention,
    _Layer,
    _positive_float,
    _positive_int,
    _RMSNorm,
    _StandaloneDecoder,
    packed_linear,
)
from .mixtral import apply_experts, normalize_expert_index


class _AfmoeAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.scale = head_dim**-0.5
        self.rotates = config["layer_types"][index] == "sliding_attention"
        self.per_head_qk_norm = True
        eps = config["rms_norm_eps"]
        self.q_norm = _RMSNorm(head_dim, eps)
        self.k_norm = _RMSNorm(head_dim, eps)
        self.gate_proj = packed_linear(config, config["hidden_size"], heads * head_dim, group, False)

    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k, rotations if self.rotates else None)

    def attention_context(self, x, q, k, v, mask):
        attended = super().attention_context(x, q, k, v, mask)
        gate = self.gate_proj(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        return attended * gate.sigmoid()


class _AfmoeRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config["hidden_size"], config["num_experts"], bias=False)
        self.top_k = config["num_experts_per_tok"]
        self.scale = config["route_scale"]
        self.use_sigmoid = config["score_func"] == "sigmoid"
        self.normalize = self.use_sigmoid and config["route_norm"]

    def forward(self, tokens, expert_bias):
        logits = self.gate(tokens).float()
        scores = logits.sigmoid() if self.use_sigmoid else logits.softmax(dim=-1)
        # The balancing bias changes selection only. Gather weights from the original scores.
        experts = (scores + expert_bias).argsort(dim=-1, descending=True, stable=True)[:, :self.top_k]
        weights = scores.gather(-1, experts)
        if self.normalize:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.scale, experts


class _AfmoeMoE(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        count, inner = config["num_experts"], config["moe_intermediate_size"]
        self.router = _AfmoeRouter(config)
        self.register_buffer("expert_bias", torch.zeros(count, dtype=torch.float32))
        expert_config = dict(config, intermediate_size=inner)
        self.experts = nn.ModuleList(_MLP(expert_config, group) for _ in range(count))
        shared = config["num_shared_experts"]
        self.shared_experts = _MLP(dict(config, intermediate_size=shared * inner), group) if shared else None

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights, experts = self.router(tokens, self.expert_bias)
        routed = apply_experts(tokens, self.experts, experts, weights).reshape_as(hidden)
        return routed if self.shared_experts is None else routed + self.shared_experts(hidden)


class _AfmoeLayer(_Layer):
    attention_class = _AfmoeAttention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.pre_mlp_layernorm = _RMSNorm(width, eps)
        self.post_mlp_layernorm = _RMSNorm(width, eps)

    def make_mlp(self, config, index, group):
        if index < config["num_dense_layers"]:
            return super().make_mlp(config, index, group)
        return _AfmoeMoE(config, group)

    def forward(self, x, rotations, mask, cache):
        attended = self.self_attn(self.input_layernorm(x), rotations, mask, cache)
        x = x + self.post_attention_layernorm(attended)
        return x + self.post_mlp_layernorm(self.mlp(self.pre_mlp_layernorm(x)))


class StandaloneAfmoe(_StandaloneDecoder):
    family = "afmoe"
    layer_class = _AfmoeLayer
    keep_in_fp32 = ("expert_bias",)

    def __init__(self, config):
        config = {
            "num_attention_heads": 16, "head_dim": 128, "num_dense_layers": 1, "rms_norm_eps": 1e-5,
            "num_experts": 64, "num_experts_per_tok": 6, "num_shared_experts": 2, "moe_intermediate_size": 1408,
            "global_attn_every_n_layers": 4, "sliding_window": 1024, "mup_enabled": False,
            "score_func": "sigmoid", "route_norm": True, "route_scale": 1.0, **config,
        }
        layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        if config.get("layer_types") is None:
            period = _positive_int(config["global_attn_every_n_layers"], "global_attn_every_n_layers")
            config["layer_types"] = [
                "full_attention" if (index + 1) % period == 0 else "sliding_attention" for index in range(layers)
            ]
        dense = config["num_dense_layers"]
        if type(dense) is not int or not 0 <= dense <= layers:
            raise ValueError("num_dense_layers must be between zero and num_hidden_layers")
        if config.get("mlp_bias") or type(config["mup_enabled"]) is not bool:
            raise ValueError("AFMoE requires bias-free MLP projections and a boolean mup_enabled")
        if dense < layers:
            count = _positive_int(config["num_experts"], "num_experts")
            if _positive_int(config["num_experts_per_tok"], "num_experts_per_tok") > count:
                raise ValueError("num_experts_per_tok exceeds num_experts")
            _positive_int(config["moe_intermediate_size"], "moe_intermediate_size")
            shared = config["num_shared_experts"]
            if type(shared) is not int or shared < 0:
                raise ValueError("num_shared_experts must be a nonnegative integer")
            if config["score_func"] not in ("sigmoid", "softmax") or type(config["route_norm"]) is not bool:
                raise ValueError("AFMoE requires sigmoid or softmax routing and a boolean route_norm")
            _positive_float(config["route_scale"], "route_scale")
            if any(config.get(key, 1) != 1 for key in ("num_expert_groups", "num_limited_groups", "n_group", "topk_group")):
                raise ValueError("Grouped AFMoE expert routing is unsupported")
        super().__init__(config)
        self.embedding_scale = math.sqrt(config["hidden_size"]) if config["mup_enabled"] else 1.0

    def prepare_embeddings(self, hidden):
        return hidden if self.embedding_scale == 1.0 else hidden * self.embedding_scale

    def normalize_checkpoint_index(self, index):
        config = self.config
        return normalize_expert_index(index, config["num_experts"], config["hidden_size"], config["moe_intermediate_size"], "AFMoE")
