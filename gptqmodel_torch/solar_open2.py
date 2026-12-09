# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Solar Open 2 hybrid grouped-query and Kimi Delta Attention."""

from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .hybrid_config import solar_open2_config
from .kda import _KDADecoder, _KDALayer
from .llama import _rotary, packed_linear


class _SolarOpen2Attention(_PartialRotaryAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.g_proj = None
        if config["use_gqa_gate"]:
            self.g_proj = packed_linear(
                config, config["hidden_size"], heads * head_dim, group, config["use_gqa_gate_bias"],
            )

    def position_qk(self, q, k, rotations):
        return (q, k) if rotations is None else super().position_qk(q, k, rotations)

    def attention_context(self, x, q, k, v, mask):
        output = super().attention_context(x, q, k, v, mask)
        if self.g_proj is not None:
            gate = self.g_proj(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
            output = output * gate.sigmoid()
        return output


class _SolarOpen2Layer(_KDALayer):
    attention_class = _SolarOpen2Attention


class StandaloneSolarOpen2(_KDADecoder):
    family = "solar_open2"
    layer_class = _SolarOpen2Layer

    def __init__(self, config):
        settings = solar_open2_config(config)
        super().__init__(settings)
        self.rotary_width = _partial_rotary_width(settings, self.head_dim, 1.0) if settings["use_rope"] else None

    def rotary_embeddings(self, position_ids, dtype):
        if self.rotary_width is not None:
            return _rotary(position_ids, self.rotary_width, self.rope, dtype)
        return None
