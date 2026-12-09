# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite's dense text decoder with checkpoint-defined pretraining multipliers."""

import math

import torch
from torch import nn

from .attention import eager_gqa
from .dense_decoder_config import granite_swa_config
from .llama import _Attention, _Layer, _rotary, _StandaloneDecoder


class _GraniteLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.self_attn.scale = config.get("attention_multiplier", 1.0)
        self.residual_multiplier = config.get("residual_multiplier", 1.0)

    def forward(self, x, rotations, mask, cache):
        delta = self.self_attn(self.input_layernorm(x), rotations, mask, cache)
        x = x + delta * self.residual_multiplier
        return x + self.mlp(self.post_attention_layernorm(x)) * self.residual_multiplier


class StandaloneGranite(_StandaloneDecoder):
    """Granite causal LM with full attention, RMSNorm and SwiGLU."""

    family = "granite"
    layer_class = _GraniteLayer
    uses_swa_schedule = False

    def __init__(self, config):
        if self.uses_swa_schedule:
            config = granite_swa_config(config)
        elif config.get("sliding_window") is not None:
            raise ValueError("Dense Granite requires full attention")
        for name in ("attention_multiplier", "residual_multiplier", "embedding_multiplier", "logits_scaling"):
            value = config.get(name, 1.0)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if config.get("logits_scaling", 1.0) == 0:
            raise ValueError("Granite logits_scaling must be nonzero")
        super().__init__(config)
        self.embedding_multiplier = config.get("embedding_multiplier", 1.0)
        self.logits_scaling = config.get("logits_scaling", 1.0)
        if self.uses_swa_schedule:
            bases = dict.fromkeys(config["layer_rope_theta"])
            self.layer_rope = {base: {**self.rope, "theta": base} for base in bases if base}

    def rotary_embeddings(self, position_ids, dtype):
        if self.uses_swa_schedule:
            return {base: _rotary(position_ids, self.head_dim, rope, dtype) for base, rope in self.layer_rope.items()}
        return super().rotary_embeddings(position_ids, dtype)

    def prepare_embeddings(self, hidden):
        return hidden * self.embedding_multiplier

    def project_logits(self, hidden):
        return super().project_logits(hidden) / self.logits_scaling


class _GraniteSWAAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.sinks = nn.Parameter(torch.zeros(heads))
        self.theta = config["layer_rope_theta"][index]

    def position_qk(self, query, key, rotations):
        return super().position_qk(query, key, rotations.get(self.theta))

    def attend(self, query, key, value, mask):
        result, _ = eager_gqa(
            query, key, value, mask, self.scale, self.repeats, 0.0, False, sinks=self.sinks, causal=True,
        )
        return result.transpose(1, 2)


class _GraniteSWALayer(_GraniteLayer):
    attention_class = _GraniteSWAAttention


class StandaloneGraniteSWA(StandaloneGranite):
    family = "granite_swa"
    layer_class = _GraniteSWALayer
    uses_swa_schedule = True

    def __init__(self, config):
        super().__init__({"tie_word_embeddings": True, "rms_norm_eps": 1e-5, **config})
