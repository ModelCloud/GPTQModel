# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed OLMo 2 decoder with post-sublayer and projected-query/key normalization."""

from torch import nn

from .llama import _MLP, _Attention, _RMSNorm, _StandaloneDecoder
from .nn import rms_norm


class _Olmo2Norm(_RMSNorm):
    def forward(self, x):
        # OLMo 2 applies the learned gain before restoring activation precision.
        return (self.weight * rms_norm(x.float(), self.eps)).to(x.dtype)


class _Olmo2Attention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        eps = config.get("rms_norm_eps", 1e-5)
        self.q_norm = _Olmo2Norm(heads * head_dim, eps)
        self.k_norm = _Olmo2Norm(kv_heads * head_dim, eps)

    def project_qkv(self, x):
        q, k, v = super().project_qkv(x)
        return self.q_norm(q), self.k_norm(k), v


class _Layer(nn.Module):
    attention_class = _Olmo2Attention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.self_attn = self.attention_class(config, index, heads, kv_heads, head_dim, group)
        eps = config.get("rms_norm_eps", 1e-5)
        self.mlp = _MLP(config, group)
        self.post_attention_layernorm = _Olmo2Norm(config["hidden_size"], eps)
        self.post_feedforward_layernorm = _Olmo2Norm(config["hidden_size"], eps)

    def forward(self, x, rotations, mask, cache):
        x = x + self.post_attention_layernorm(self.self_attn(x, rotations, mask, cache))
        return x + self.post_feedforward_layernorm(self.mlp(x))


class StandaloneOlmo2(_StandaloneDecoder):
    family = "olmo2"
    layer_class = _Layer

    def __init__(self, config):
        if config.get("sliding_window") is not None or config.get("mlp_bias"):
            raise ValueError("OLMo2 uses full attention and bias-free feedforward projections")
        super().__init__(config)
        self.model.norm = _Olmo2Norm(config["hidden_size"], config.get("rms_norm_eps", 1e-5))
