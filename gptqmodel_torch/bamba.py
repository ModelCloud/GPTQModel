# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bamba decoder with alternating grouped state-space and partial-rotary attention layers."""

import math

from torch import nn

from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .hybrid_decoder import HybridDecoder
from .llama import _MLP, _RMSNorm, _rotary
from .mamba2 import _Mixer


class _BambaLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.input_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.pre_ff_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.feed_forward = _MLP(config, group)
        if index in config["attn_layer_indices"]:
            self.self_attn = _PartialRotaryAttention(config, index, heads, kv_heads, head_dim, group)
        else:
            self.mamba = _Mixer(
                {
                    **config,
                    "intermediate_size": config["hidden_size"] * config.get("mamba_expand", 2),
                    "num_heads": config.get("mamba_n_heads", 128),
                    "head_dim": config.get("mamba_d_head", 64),
                    "n_groups": config.get("mamba_n_groups", 1),
                    "state_size": config.get("mamba_d_state", 256),
                    "conv_kernel": config.get("mamba_d_conv", 4),
                    "chunk_size": config.get("mamba_chunk_size", 256),
                    "time_step_limit": config.get("time_step_limit") or (0.0, math.inf),
                    "layer_norm_epsilon": config["rms_norm_eps"],
                    "use_bias": config.get("mamba_proj_bias", False),
                    "use_conv_bias": config.get("mamba_conv_bias", True),
                },
                index,
                group,
            )

    def forward(self, x, rotations, mask, recurrent_mask, cache):
        h = self.input_layernorm(x)
        if hasattr(self, "self_attn"):
            x = x + self.self_attn(h, rotations, mask, cache)
        else:
            x = x + self.mamba(h, recurrent_mask, cache)
        return x + self.feed_forward(self.pre_ff_layernorm(x))


class StandaloneBamba(HybridDecoder):
    family = "bamba"
    layer_class = _BambaLayer

    def __init__(self, config):
        config = {"rms_norm_eps": 1e-5, "num_key_value_heads": 8, **config}
        indices = config.get("attn_layer_indices") or []
        if any(type(i) is not int or i < 0 or i >= config["num_hidden_layers"] for i in indices) or len(
            set(indices)
        ) != len(indices):
            raise ValueError("Invalid Bamba attention layer indices")
        schedule = [
            "full_attention" if i in indices else "linear_attention" for i in range(config["num_hidden_layers"])
        ]
        if (
            config.pop("layer_types", schedule) != schedule
            or config.get("sliding_window") is not None
            or config.get("qk_layernorm")
        ):
            raise ValueError("Unsupported Bamba layer configuration")
        super().__init__({**config, "attn_layer_indices": indices})
        self.rotary_width = _partial_rotary_width(config, self.head_dim, 0.5)

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)
