# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Apertus decoders with trainable xIELU and optional pruned output vocabulary."""

from functools import partial
from types import SimpleNamespace

from torch import nn

from .activations import ACT2FN
from .apertus_layers import ApertusMLP
from .llama import _Attention, _positive_int, _RMSNorm, _StandaloneDecoder, packed_linear


class _ApertusLayer(nn.Module):
    def __init__(self, config, index, heads, kv, dim, group):
        super().__init__()
        self.self_attn = _Attention(config, index, heads, kv, dim, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.attention_layernorm = _RMSNorm(width, eps)
        self.feedforward_layernorm = _RMSNorm(width, eps)
        self.mlp = ApertusMLP(SimpleNamespace(**config), linear=partial(packed_linear, config, group_size=group))

    def forward(self, x, rotations, mask, cache):
        x = x + self.self_attn(self.attention_layernorm(x), rotations, mask, cache)
        return x + self.mlp(self.feedforward_layernorm(x))


class StandaloneApertus(_StandaloneDecoder):
    family = "apertus"
    layer_class = _ApertusLayer
    default_vocab = 131072

    def __init__(self, config):
        settings = {
            "vocab_size": self.default_vocab,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "hidden_act": "xielu",
            "rms_norm_eps": 1e-5,
            **config,
        }
        if settings["hidden_act"] not in ACT2FN:
            raise ValueError(f"Unsupported Apertus activation {settings['hidden_act']!r}")
        if settings.get("rope_parameters") is None and settings.get("rope_scaling") is None:
            settings["rope_parameters"] = {
                "rope_type": "llama3",
                "rope_theta": 12000000.0,
                "factor": 8.0,
                "original_max_position_embeddings": 8192,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
            }
        super().__init__(settings)


class StandaloneApertus1p5Text(StandaloneApertus):
    family = "apertus1p5_text"
    default_vocab = 266752

    def __init__(self, config):
        super().__init__(config)
        output = config.get("output_vocab_size")
        if output is not None:
            output = _positive_int(output, "output_vocab_size")
            if output > self.config["vocab_size"] or (
                output < self.config["vocab_size"] and config.get("tie_word_embeddings")
            ):
                raise ValueError("Pruned Apertus output heads must be untied and fit inside the input vocabulary")
            if output != self.config["vocab_size"]:
                self.lm_head = nn.Linear(self.config["hidden_size"], output, bias=False)
                self.eval()
