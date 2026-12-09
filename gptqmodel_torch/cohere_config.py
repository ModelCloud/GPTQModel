# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for Cohere decoders."""

from .model_config import _positive_int


def periodic_attention_layers(count, period):
    return ["sliding_attention" if (i + 1) % period else "full_attention" for i in range(count)]


def cohere2_config(config):
    config = dict(config)
    config.setdefault("sliding_window", 4096)
    count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
    kinds = config.get("layer_types")
    if kinds is None:
        pattern = _positive_int(config.get("sliding_window_pattern", 4), "sliding_window_pattern")
        kinds = periodic_attention_layers(count, pattern)
    config["layer_types"] = kinds
    return config
