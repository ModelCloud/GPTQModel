# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Cohere2 decoder with local rotary and global position-free attention."""

from .cohere import StandaloneCohere, _CohereAttention, _Layer
from .cohere_config import cohere2_config


class _Cohere2Attention(_CohereAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.use_rope = config["layer_types"][index] == "sliding_attention"

    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k, rotations) if self.use_rope else (q, k)


class _Cohere2Layer(_Layer):
    attention_class = _Cohere2Attention


class StandaloneCohere2(StandaloneCohere):
    family = "cohere2"
    default_theta = 10000.0
    supports_sliding = True
    layer_class = _Cohere2Layer

    def __init__(self, config):
        super().__init__(cohere2_config(config))
