# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite's dense text decoder with checkpoint-defined pretraining multipliers."""


import torch
from torch import nn

from .attention import eager_gqa
from .dense_decoder_config import granite_config
from .llama import _Attention, _Layer, _rotary, _StandaloneDecoder


class _GraniteLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.self_attn.scale = config["attention_multiplier"]
        self.residual_multiplier = config["residual_multiplier"]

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
        config = granite_config(config, sliding=self.uses_swa_schedule)
        super().__init__(config)
        self.embedding_multiplier = config["embedding_multiplier"]
        self.logits_scaling = config["logits_scaling"]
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
            sink_lse_in_input_dtype=True,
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
