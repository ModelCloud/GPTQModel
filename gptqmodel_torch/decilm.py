# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed DeciLM with independent KV-head counts in each decoder layer."""

from .llama import _Layer, _positive_int, _ScaledRotaryDecoder


class _DeciLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, config["num_key_value_heads_per_layer"][index], head_dim, group)


class StandaloneDeciLM(_ScaledRotaryDecoder):
    family = "deci"
    layer_class = _DeciLayer
    include_cache_length = True

    def __init__(self, config):
        config = dict(config)
        if config.get("block_configs") is not None:
            raise ValueError(
                "The dense DeciLM route requires num_key_value_heads_per_layer, without NAS block_configs"
            )
        if config.get("sliding_window") is not None:
            raise ValueError("Dense DeciLM requires full causal attention")
        heads = _positive_int(config.get("num_attention_heads", 32), "num_attention_heads")
        count = _positive_int(config.get("num_hidden_layers", 32), "num_hidden_layers")
        config.setdefault("num_attention_heads", heads)
        config.setdefault("num_hidden_layers", count)
        config.setdefault("hidden_size", 4096)
        config.setdefault("intermediate_size", 11008)
        config.setdefault("vocab_size", 32000)
        if config.get("num_key_value_heads_per_layer") is None:
            kv_heads = config.get("num_key_value_heads")
            config["num_key_value_heads_per_layer"] = [heads if kv_heads is None else kv_heads] * count
        schedule = config["num_key_value_heads_per_layer"]
        if (
            not isinstance(schedule, list)
            or len(schedule) != count
            or any(type(kv) is not int or kv <= 0 or heads % kv for kv in schedule)
        ):
            raise ValueError("num_key_value_heads_per_layer must contain one positive divisor per decoder layer")
        if config.get("head_dim", config["hidden_size"] // heads) * heads != config["hidden_size"]:
            raise ValueError("DeciLM requires hidden_size to equal head_dim times num_attention_heads")
        super().__init__(config)

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()


def deci_decoder(config):
    if config.get("block_configs") is not None:
        from .decilm_nas import StandaloneDeciNAS

        return StandaloneDeciNAS
    return StandaloneDeciLM
