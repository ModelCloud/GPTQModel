# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MobileLLM with one set of packed projections per physical layer."""

from .dense_decoder_config import mobilellm_config
from .llama import _Layer, _ScaledRotaryDecoder


class _MobileLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        repetitions = 1 + config["layer_sharing"]
        self.cache_slots = range(index * repetitions, (index + 1) * repetitions)

    def forward(self, x, rotations, mask, cache):
        for slot in self.cache_slots:
            x = super().forward(x, rotations, mask, cache, cache_slot=slot)
        return x


class StandaloneMobileLLM(_ScaledRotaryDecoder):
    family = "mobilellm"
    layer_class = _MobileLayer

    def __init__(self, config):
        super().__init__(mobilellm_config(config))
        if self.head_dim * self.config["num_attention_heads"] != self.config["hidden_size"]:
            raise ValueError("MobileLLM head dimensions must cover hidden_size")
        if self.rope["type"] not in ("default", "linear", "dynamic"):
            raise ValueError("Unsupported MobileLLM rotary scaling")
        self.layer_repetitions = 1 + self.config["layer_sharing"]
        self.layer_windows *= self.layer_repetitions

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()
