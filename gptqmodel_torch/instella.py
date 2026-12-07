# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Instella decoder with full-projection query and key normalization."""

from torch import nn

from .llama import _MLP, _positive_int, _ProjectedNormAttention, _RMSNorm, _StandaloneDecoder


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
        settings = {
            "vocab_size": 50304, "hidden_size": 4096, "intermediate_size": 11008,
            "num_hidden_layers": 32, "num_attention_heads": 32, "rms_norm_eps": 1e-5,
            **config,
        }
        width = _positive_int(settings["hidden_size"], "hidden_size")
        heads = _positive_int(settings["num_attention_heads"], "num_attention_heads")
        if width % heads or settings.get("head_dim", width // heads) != width // heads:
            raise ValueError("Instella derives head_dim from hidden_size and num_attention_heads")
        if settings.get("mlp_bias") or settings.get("sliding_window") is not None:
            raise ValueError("Instella requires bias-free MLP projections and full causal attention")
        super().__init__(settings)
