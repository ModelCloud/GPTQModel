# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed LFM3 text with layer-specific rotary tables and hybrid cache state."""

import torch
from torch import nn

from .checkpoint import rename_checkpoint_keys
from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .lfm2 import _Lfm2Block, _LfmDecoder
from .llama import _positive_float, _positive_int
from .nn import rotary_cos_sin


class _Lfm3Attention(_PartialRotaryAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.kind = config["layer_types"][index]
        if config["use_attention_gate"]:
            self.g_proj = nn.Linear(config["hidden_size"], heads, bias=False)

    def position_qk(self, q, k, rotations):
        query, key = super().position_qk(q, k, rotations[self.kind])
        return query.to(q.dtype), key.to(k.dtype)

    def attention_context(self, x, q, k, v, mask):
        context = super().attention_context(x, q, k, v, mask)
        if hasattr(self, "g_proj"):
            context = context * self.g_proj(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        return context


class _Lfm3Block(_Lfm2Block):
    attention_class = _Lfm3Attention


class StandaloneLfm3(_LfmDecoder):
    family = "lfm3"
    layer_class = _Lfm3Block

    def __init__(self, config, *, omni_rotary=False):
        settings = {
            "num_key_value_heads": 4, "sliding_window": 256, "head_dim": 128,
            "conv_L_cache": 7, "conv_bias": False, "use_attention_gate": True,
            "use_sandwich_norm": True, "tie_word_embeddings": True, **config,
            "rms_norm_eps": config.get("norm_eps", 1e-5),
        }
        count = _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers")
        schedule = settings.get("layer_types")
        if schedule is None:
            schedule = ["conv"] * count
            schedule[2::4] = ["full_attention"] * len(schedule[2::4])
            schedule[4::4] = ["sliding_attention"] * len(schedule[4::4])
        if not isinstance(schedule, list) or len(schedule) != count or any(
            kind not in ("conv", "full_attention", "sliding_attention") for kind in schedule
        ):
            raise ValueError("LFM3 requires one convolution, full attention or sliding attention type per layer")
        if "sliding_attention" in schedule:
            _positive_int(settings["sliding_window"], "sliding_window")
        for option in ("conv_bias", "use_attention_gate", "use_sandwich_norm"):
            if type(settings[option]) is not bool:
                raise ValueError(f"{option} must be a boolean")
        if settings.get("mlp_bias"):
            raise ValueError("LFM3 requires bias-free feed-forward projections")
        _positive_int(settings["conv_L_cache"], "conv_L_cache")

        rotary = settings.get("rope_parameters")
        if rotary is None:
            rotary = {
                "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.5, "rope_theta": 1e6},
                "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
            }
        if not isinstance(rotary, dict):
            raise ValueError("LFM3 requires rotary parameters by attention type")
        super().__init__({**settings, "layer_types": schedule, "rope_parameters": None})
        self.config["rope_parameters"] = rotary
        # Omni keeps the full split-half layout for default partial RoPE and rounds its tables before rotation.
        self.omni_rotary = omni_rotary
        self.rotary_by_kind = {}
        for kind in dict.fromkeys(schedule):
            if kind == "conv":
                continue
            props = rotary.get(kind)
            if not isinstance(props, dict) or props.get("rope_type", "default") not in ("default", "proportional"):
                raise ValueError(f"Invalid LFM3 rotary parameters for {kind}")
            theta = _positive_float(props.get("rope_theta"), "rope_theta")
            proportional = props.get("rope_type") == "proportional"
            zero_tail = proportional or omni_rotary
            if zero_tail:
                factor = _positive_float(props.get("partial_rotary_factor", 1.0), "partial_rotary_factor")
                if factor > 1:
                    raise ValueError("partial_rotary_factor must be at most one")
                width = 2 * int(factor * self.head_dim // 2)
            else:
                width = _partial_rotary_width({"rope_parameters": props}, self.head_dim, 1.0)
            scale = _positive_float(props.get("factor", 1.0), "factor") if proportional else 1.0
            self.rotary_by_kind[kind] = (theta, width, zero_tail, scale)

    def rotary_embeddings(self, position_ids, dtype):
        rotations = {}
        for kind, (theta, width, zero_tail, scale) in self.rotary_by_kind.items():
            base_width = self.head_dim if zero_tail else width
            exponent = torch.arange(0, base_width, 2, device=position_ids.device, dtype=torch.float32) / base_width
            inverse = (theta ** exponent).reciprocal()
            if zero_tail:
                inverse[width // 2:] = 0
                inverse /= scale
            table_dtype = dtype if self.omni_rotary else torch.float32
            cos, sin = rotary_cos_sin(position_ids, inverse, table_dtype)
            rotations[kind] = (cos.float().unsqueeze(1), sin.float().unsqueeze(1))
        return rotations

    @staticmethod
    def normalize_checkpoint_index(index):
        return rename_checkpoint_keys(
            index, lambda name: name.replace(".self_attn.gate_proj.", ".self_attn.g_proj."), "LFM3",
        )
