# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed OLMo 2 decoder with post-sublayer and projected-query/key normalization."""

from torch import nn

from .dense_decoder_config import olmo2_config
from .llama import _MLP, _ProjectedNormAttention, _RMSNorm, _StandaloneDecoder
from .nn import rms_norm_with_float32_gain
from .olmoe import StandaloneOlmoe, _OlmoeExperts


class _Olmo2Norm(_RMSNorm):
    def forward(self, x):
        # OLMo 2 applies the learned gain before restoring activation precision.
        return rms_norm_with_float32_gain(x, self.weight, self.eps)


class _Olmo2Attention(_ProjectedNormAttention):
    norm_class = _Olmo2Norm


class _Layer(nn.Module):
    attention_class = _Olmo2Attention
    norm_class = _Olmo2Norm
    mlp_class = _MLP

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.self_attn = self.attention_class(config, index, heads, kv_heads, head_dim, group)
        eps = config.get("rms_norm_eps", 1e-5)
        self.mlp = self.mlp_class(config, group)
        self.post_attention_layernorm = self.norm_class(config["hidden_size"], eps)
        self.post_feedforward_layernorm = self.norm_class(config["hidden_size"], eps)

    def forward(self, x, rotations, mask, cache):
        x = x + self.post_attention_layernorm(self.self_attn(x, rotations, mask, cache))
        return x + self.post_feedforward_layernorm(self.mlp(x))


class StandaloneOlmo2(_StandaloneDecoder):
    family = "olmo2"
    layer_class = _Layer
    norm_class = _Olmo2Norm

    def __init__(self, config):
        super().__init__(olmo2_config(config))



class _FlexOlmoLayer(_Layer):
    mlp_class = _OlmoeExperts


class StandaloneFlexOlmo(StandaloneOlmoe):
    family = "flex_olmo"
    layer_class = _FlexOlmoLayer
    norm_class = _Olmo2Norm
    default_experts = 7
    default_top_k = 5

    def __init__(self, config):
        super().__init__({"rms_norm_eps": 1e-6, "rope_theta": 500000.0, **config})
