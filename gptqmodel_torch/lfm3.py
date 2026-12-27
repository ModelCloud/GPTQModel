# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed LFM3 text with layer-specific rotary tables and hybrid cache state."""

import torch
from torch import nn

from .checkpoint import rename_checkpoint_keys
from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .lfm2 import _Lfm2Block, _LfmDecoder, export_lfm_mlp_key, normalize_lfm2_mlp_index
from .lfm_config import lfm3_config
from .llama import _positive_float
from .nn import rotary_cos_sin


class _Lfm3Attention(_PartialRotaryAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.kind = config["layer_types"][index]
        self.g_proj = nn.Linear(config["hidden_size"], heads, bias=False) if config["use_attention_gate"] else None

    def position_qk(self, q, k, rotations):
        query, key = super().position_qk(q, k, rotations[self.kind])
        return query.to(q.dtype), key.to(k.dtype)

    def attention_context(self, x, q, k, v, mask):
        context = super().attention_context(x, q, k, v, mask)
        if self.g_proj is not None:
            context = context * self.g_proj(x).sigmoid().transpose(1, 2).unsqueeze(-1)
        return context


class _Lfm3Block(_Lfm2Block):
    attention_class = _Lfm3Attention


class StandaloneLfm3(_LfmDecoder):
    family = "lfm3"
    layer_class = _Lfm3Block
    checkpoint_export_key = staticmethod(export_lfm_mlp_key)

    def __init__(self, config, *, omni_rotary=False):
        settings = lfm3_config(config)
        schedule = settings["layer_types"]
        rotary = settings["rope_parameters"]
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
        index = normalize_lfm2_mlp_index(index)

        def rename(name):
            return name.replace(".self_attn.gate_proj.", ".self_attn.g_proj.").replace(
                ".self_attn.gate.", ".self_attn.g_proj."
            )

        return rename_checkpoint_keys(index, rename, "LFM3")
