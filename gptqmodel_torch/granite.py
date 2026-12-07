# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite's dense text decoder with checkpoint-defined pretraining multipliers."""

import math

from .llama import _Layer, _StandaloneDecoder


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

    def __init__(self, config):
        if config.get("sliding_window") is not None:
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

    def prepare_embeddings(self, hidden):
        return hidden * self.embedding_multiplier

    def project_logits(self, hidden):
        return super().project_logits(hidden) / self.logits_scaling
