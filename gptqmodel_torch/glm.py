# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed GLM and GLM-4 dense causal decoders."""

from .checkpoint import split_gate_up_index
from .decoder_variants import _partial_rotary_width
from .llama import _RMSNorm, _rotary, _StandaloneDecoder
from .native_dense import _InterleavedRotaryLayer


class _Glm4Layer(_InterleavedRotaryLayer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.post_self_attn_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.post_mlp_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])

    def forward(self, x, rotations, mask, cache):
        update = self.self_attn(self.input_layernorm(x), rotations, mask, cache)
        x = x + self.post_self_attn_layernorm(update)
        return x + self.post_mlp_layernorm(self.mlp(self.post_attention_layernorm(x)))


class StandaloneGlm(_StandaloneDecoder):
    family = "glm"
    layer_class = _InterleavedRotaryLayer

    def __init__(self, config):
        if config.get("mlp_bias"):
            raise ValueError("GLM requires bias-free feedforward projections")
        config = {
            "num_key_value_heads": 2,
            "head_dim": 128,
            "attention_bias": True,
            "rms_norm_eps": 1.5625e-7,
            **config,
        }
        super().__init__(config)
        self.rotary_width = _partial_rotary_width(config, self.head_dim, 0.5)

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)

    def normalize_checkpoint_index(self, index):
        return split_gate_up_index(index, self.config)


class StandaloneGlm4(StandaloneGlm):
    family = "glm4"
    layer_class = _Glm4Layer
