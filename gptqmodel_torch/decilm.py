# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed DeciLM with independent KV-head counts in each decoder layer."""

from .decilm_config import decilm_config
from .llama import _Layer, _ScaledRotaryDecoder


class _DeciLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, config["num_key_value_heads_per_layer"][index], head_dim, group)


class StandaloneDeciLM(_ScaledRotaryDecoder):
    family = "deci"
    layer_class = _DeciLayer
    include_cache_length = True

    def __init__(self, config):
        super().__init__(decilm_config(config))

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()


def deci_decoder(config):
    if config.get("block_configs") is not None:
        from .decilm_nas import StandaloneDeciNAS

        return StandaloneDeciNAS
    return StandaloneDeciLM
