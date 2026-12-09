# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bamba decoder with alternating grouped state-space and partial-rotary attention layers."""

from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .hybrid_config import bamba_config
from .hybrid_decoder import HybridDecoder, SequentialHybridLayer
from .llama import _MLP, _RMSNorm, _rotary
from .mamba2 import _Mixer


class _BambaLayer(SequentialHybridLayer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.input_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.pre_ff_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.feed_forward = _MLP(config, group)
        if index in config["attn_layer_indices"]:
            self.self_attn = _PartialRotaryAttention(config, index, heads, kv_heads, head_dim, group)
        else:
            self.mamba = _Mixer.from_hybrid_config(config, index, group, default_head_dim=64)


class StandaloneBamba(HybridDecoder):
    family = "bamba"
    layer_class = _BambaLayer

    def __init__(self, config):
        config = bamba_config(config)
        super().__init__(config)
        self.rotary_width = _partial_rotary_width(config, self.head_dim, 0.5)

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)
