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


def cohere2_moe_config(config):
    config = dict(config)
    count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
    prefix = config.get("first_k_dense_replace", 0)
    if type(prefix) is not int or not 0 <= prefix <= count:
        raise ValueError("first_k_dense_replace must be a valid layer count")
    if config.get("mlp_layer_types") is None:
        config["mlp_layer_types"] = ["dense"] * prefix + ["sparse"] * (count - prefix)
    kinds = config["mlp_layer_types"]
    if (
        not isinstance(kinds, list)
        or len(kinds) != count
        or any(kind not in ("sparse", "dense") for kind in kinds)
    ):
        raise ValueError("mlp_layer_types must declare dense or sparse for every layer")
    if config.get("layer_types") is None:
        patterns = (
            (prefix, "prefix_dense_sliding_window_pattern", 1),
            (count - prefix, "sliding_window_pattern", 4),
        )
        config["layer_types"] = []
        for length, key, default in patterns:
            pattern = _positive_int(config.get(key, default), key)
            config["layer_types"].extend(periodic_attention_layers(length, pattern))
    if config.get("prefix_dense_intermediate_size") is None:
        config["prefix_dense_intermediate_size"] = config["intermediate_size"]
    _positive_int(config["prefix_dense_intermediate_size"], "prefix_dense_intermediate_size")
    config.setdefault("head_dim", 128)
    experts = _positive_int(config.setdefault("num_experts", 8), "num_experts")
    if _positive_int(config.setdefault("num_experts_per_tok", 2), "num_experts_per_tok") > experts:
        raise ValueError("num_experts_per_tok exceeds num_experts")
    if type(config.setdefault("num_shared_experts", 0)) is not int or config["num_shared_experts"] < 0:
        raise ValueError("num_shared_experts must be a nonnegative integer")
    if config.setdefault("shared_expert_combination_strategy", "average") not in ("average", "sum"):
        raise ValueError("Unsupported shared_expert_combination_strategy")
    if config.setdefault("expert_selection_fn", "softmax") not in ("softmax", "sigmoid"):
        raise ValueError("Unsupported expert_selection_fn")
    if type(config.setdefault("norm_topk_prob", True)) is not bool:
        raise ValueError("norm_topk_prob must be a boolean")
    config.setdefault("layer_norm_eps", 1e-5)
    config.setdefault("rms_norm_eps", None)
    return config
