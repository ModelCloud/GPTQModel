# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Cohere2 decoder with local rotary and global position-free attention."""

from .cohere import StandaloneCohere, _CohereAttention, _Layer
from .llama import _positive_int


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
        config = dict(config)
        config.setdefault("sliding_window", 4096)
        count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        kinds = config.get("layer_types")
        if kinds is None:
            pattern = _positive_int(config.get("sliding_window_pattern", 4), "sliding_window_pattern")
            kinds = ["sliding_attention" if (i + 1) % pattern else "full_attention" for i in range(count)]
        if not isinstance(kinds, list) or len(kinds) != count or any(
            kind not in ("full_attention", "sliding_attention") for kind in kinds
        ):
            raise ValueError("layer_types must declare full or sliding attention for each Cohere2 layer")
        if "sliding_attention" in kinds and config["sliding_window"] is None:
            raise ValueError("Cohere2 sliding layers require a positive sliding_window")
        config["layer_types"] = kinds
        super().__init__(config)
