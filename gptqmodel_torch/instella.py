# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Instella decoder with full-projection query and key normalization."""

from torch import nn

from .dense_decoder_config import instella_config
from .llama import _MLP, _ProjectedNormAttention, _RMSNorm, _StandaloneDecoder


class _InstellaLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, dim, group):
        super().__init__()
        self.self_attn = _ProjectedNormAttention(config, index, heads, kv_heads, dim, group)
        self.mlp = _MLP(config, group)
        self.pre_attention_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.pre_feedforward_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])

    def forward(self, x, rotations, mask, cache):
        x = x + self.self_attn(self.pre_attention_layernorm(x), rotations, mask, cache)
        return x + self.mlp(self.pre_feedforward_layernorm(x))


class StandaloneInstella(_StandaloneDecoder):
    family = "instella"
    layer_class = _InstellaLayer

    def __init__(self, config):
        super().__init__(instella_config(config))
