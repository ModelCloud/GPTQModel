# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed DiffLlama causal decoder."""

import math

import torch

from .diffllama_attention import DifferentialMaps
from .llama import _Attention, _Layer, _positive_int, _StandaloneDecoder


class _DifferentialAttention(DifferentialMaps, _Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.initialize_lambda(index, config["lambda_std_dev"])
        self.eps = config["rms_norm_eps"]
        self.scaling = head_dim**-0.5
        self.attention_dropout = config.get("attention_dropout", 0.0)
        self.implementation = config.get("attn_implementation", "eager")

    def attend(self, q, k, v, mask):
        output, _ = self.differential_context(
            q, k, v, mask, groups=self.repeats, eps=self.eps, implementation=self.implementation
        )
        return output


class _DifferentialLayer(_Layer):
    attention_class = _DifferentialAttention


class StandaloneDiffLlama(_StandaloneDecoder):
    family = "diffllama"
    layer_class = _DifferentialLayer

    def __init__(self, config):
        config = {
            "vocab_size": 32000,
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "num_hidden_layers": 16,
            "num_attention_heads": 32,
            "rms_norm_eps": 1e-5,
            "lambda_std_dev": 0.1,
            **config,
        }
        if _positive_int(config["num_attention_heads"], "num_attention_heads") % 2:
            raise ValueError("Differential attention requires an even number of query heads")
        deviation = config["lambda_std_dev"]
        if type(deviation) not in (int, float) or not math.isfinite(deviation) or deviation < 0:
            raise ValueError("lambda_std_dev must be finite and nonnegative")
        if config.get("sliding_window") is not None:
            raise ValueError("DiffLlama requires full causal attention")
        self.implementation = config.get("attn_implementation", "eager")
        self._validate_implementation(self.implementation)
        super().__init__(config)

    def padding_attention_mask(self, causal, padding, dtype):
        keep = super().padding_attention_mask(causal, padding, dtype)
        if self.implementation == "eager":
            # Native 2-D padding becomes a finite additive mask. Explicit 4-D
            # boolean masks retain their distinct fully-masked-row behavior.
            return torch.zeros_like(keep, dtype=dtype).masked_fill(~keep, torch.finfo(dtype).min)
        return keep

    @staticmethod
    def _validate_implementation(name):
        if name not in ("eager", "sdpa"):
            raise ValueError("DiffLlama supports eager and sdpa attention")

    def set_attn_implementation(self, name):
        self._validate_implementation(name)
        self.implementation = name
        for layer in self.model.layers:
            layer.self_attn.implementation = name
