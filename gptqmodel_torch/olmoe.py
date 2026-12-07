# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone OLMoE with projection-wide RMS normalization and sparse SiLU experts."""

import math

from torch import nn

from .llama import _Attention, _Layer, _positive_int, _RMSNorm, _StandaloneDecoder
from .mixtral import SparseExpertMLP, normalize_expert_index


class _OlmoeAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.q_norm = _RMSNorm(heads * head_dim, config["rms_norm_eps"])
        self.k_norm = _RMSNorm(kv_heads * head_dim, config["rms_norm_eps"])
        self.clip_qkv = config.get("clip_qkv")

    def project_qkv(self, x):
        q, k, v = super().project_qkv(x)
        if self.clip_qkv is not None:
            q = q.clamp(-self.clip_qkv, self.clip_qkv)
            k = k.clamp(-self.clip_qkv, self.clip_qkv)
            v = v.clamp(-self.clip_qkv, self.clip_qkv)
        return self.q_norm(q), self.k_norm(k), v


class _OlmoeExperts(SparseExpertMLP):
    def __init__(self, config, group):
        super().__init__(config, group, renormalize=config["norm_topk_prob"])


class _OlmoeLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.self_attn = _OlmoeAttention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _OlmoeExperts(config, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = _RMSNorm(width, eps)
        self.post_attention_layernorm = _RMSNorm(width, eps)


class StandaloneOlmoe(_StandaloneDecoder):
    family = "olmoe"
    layer_class = _OlmoeLayer
    default_experts = 64
    default_top_k = 8

    def __init__(self, config):
        config = dict(config)
        count = _positive_int(
            config.setdefault("num_local_experts", config.get("num_experts", self.default_experts)), "num_experts"
        )
        if count != config.get("num_experts", count):
            raise ValueError(f"Conflicting {self.family} expert counts")
        if _positive_int(config.setdefault("num_experts_per_tok", self.default_top_k), "num_experts_per_tok") > count:
            raise ValueError("num_experts_per_tok exceeds num_experts")
        if type(config.setdefault("norm_topk_prob", False)) is not bool:
            raise ValueError("norm_topk_prob must be a boolean")
        clip = config.get("clip_qkv")
        if clip is not None and (type(clip) not in (float, int) or not math.isfinite(clip) or clip < 0):
            raise ValueError("clip_qkv must be a finite nonnegative number")
        if config.get("sliding_window") is not None or config.get("mlp_bias"):
            raise ValueError(f"{self.family} requires full attention and bias-free expert projections")
        config.setdefault("rms_norm_eps", 1e-5)
        super().__init__(config)

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index,
            self.config["num_local_experts"],
            self.config["hidden_size"],
            self.config["intermediate_size"],
            self.family,
        )
