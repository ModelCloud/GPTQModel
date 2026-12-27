# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone packed Cohere Command R inference."""

import math

import torch
from torch import nn

from .llama import _MLP, _Attention, _positive_float, _StandaloneDecoder
from .nn import rms_norm


class _LayerNorm(nn.Module):
    def __init__(self, shape, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(shape))
        self.eps = eps

    def forward(self, x):
        values = x.float()
        centered = values - values.mean(-1, keepdim=True)
        return self.weight * rms_norm(centered, self.eps).to(x.dtype)


class _CohereAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.per_head_qk_norm = config.get("use_qk_norm", False)
        if self.per_head_qk_norm:
            eps = config.get("layer_norm_eps", 1e-5)
            self.q_norm = _LayerNorm((heads, head_dim), eps)
            self.k_norm = _LayerNorm((kv_heads, head_dim), eps)

    def position_qk(self, q, k, rotations):
        cos, sin = (table.float() for table in rotations)

        def rotate(x):
            values = x.float()
            skew = torch.stack((-values[..., 1::2], values[..., ::2]), dim=-1).flatten(-2)
            return (values * cos + skew * sin).to(x.dtype)

        return rotate(q), rotate(k)


class _Layer(nn.Module):
    attention_class = _CohereAttention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.self_attn = self.attention_class(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _MLP(config, group)
        self.input_layernorm = _LayerNorm(config["hidden_size"], config.get("layer_norm_eps", 1e-5))

    def forward(self, x, rotations, mask, cache):
        normalized = self.input_layernorm(x)
        return x + self.self_attn(normalized, rotations, mask, cache) + self.mlp(normalized)


class StandaloneCohere(_StandaloneDecoder):
    family = "cohere"
    default_theta = 500000.0
    supports_sliding = False
    layer_class = _Layer

    def __init__(self, config):
        if not self.supports_sliding and config.get("sliding_window") is not None:
            raise ValueError("Cohere requires full attention")
        if config.get("mlp_bias"):
            raise ValueError("Cohere requires bias-free feedforward projections")
        if type(config.get("use_qk_norm", False)) is not bool:
            raise ValueError("use_qk_norm must be a boolean")
        config = dict(config)
        config.setdefault("tie_word_embeddings", True)
        config.setdefault("rope_theta", self.default_theta)
        eps = _positive_float(config.get("layer_norm_eps", 1e-5), "layer_norm_eps")
        scale = config.get("logit_scale", 0.0625)
        if type(scale) not in (int, float) or not math.isfinite(scale):
            raise ValueError("logit_scale must be a finite number")
        super().__init__(config)
        self.logit_scale = scale
        self.model.norm = _LayerNorm(config["hidden_size"], eps)

    def rotary_embeddings(self, position_ids, dtype):
        # Each frequency rotates consecutive channels, rather than two half-heads.
        tables = super().rotary_embeddings(position_ids, dtype)
        return tuple(table[..., : self.head_dim // 2].repeat_interleave(2, dim=-1) for table in tables)

    def project_logits(self, hidden):
        return super().project_logits(hidden) * self.logit_scale
