# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MobileLLM with one set of packed projections per physical layer."""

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
        settings = {
            "vocab_size": 32000, "hidden_size": 576, "intermediate_size": 1536,
            "num_hidden_layers": 30, "num_attention_heads": 9, "num_key_value_heads": 3,
            "rms_norm_eps": 1e-5, "share_embedding": True, "layer_sharing": False,
            **config,
        }
        for name in ("share_embedding", "layer_sharing", "tie_word_embeddings"):
            if type(settings.get(name, False)) is not bool:
                raise ValueError(f"MobileLLM {name} must be a boolean")
        settings["tie_word_embeddings"] = settings["share_embedding"] or settings.get("tie_word_embeddings", False)
        super().__init__(settings)
        if self.head_dim * settings["num_attention_heads"] != settings["hidden_size"]:
            raise ValueError("MobileLLM head dimensions must cover hidden_size")
        if self.rope["type"] not in ("default", "linear", "dynamic"):
            raise ValueError("Unsupported MobileLLM rotary scaling")
        self.layer_repetitions = 1 + settings["layer_sharing"]
        self.layer_windows *= self.layer_repetitions

    def run_layers(self, x, input_ids, rotations, masks, cache):
        for layer in self.model.layers:
            x = layer(x, rotations, masks[None], cache)
        return x

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()
