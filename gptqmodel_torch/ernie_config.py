# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for ERNIE text decoders."""

from .model_config import _positive_float, _positive_int


def ernie45_config(config):
    bias = config.get("use_bias") is True
    if config.get("use_bias") is not None and type(config["use_bias"]) is not bool:
        raise ValueError("ERNIE use_bias must be a boolean or null")
    return {
        "tie_word_embeddings": True, "rms_norm_eps": 1e-5,
        **config, "attention_bias": bias, "mlp_bias": bias,
    }


def ernie45_moe_config(config):
    config = {
        "moe_num_experts": 64, "moe_k": 6, "moe_intermediate_size": 1536, "moe_num_shared_experts": 2,
        "moe_norm_min": 1e-12, "moe_layer_start_index": 1, "moe_layer_end_index": -1, "moe_layer_interval": 1,
        **config,
    }
    experts = _positive_int(config["moe_num_experts"], "moe_num_experts")
    if _positive_int(config["moe_k"], "moe_k") > experts:
        raise ValueError("ERNIE moe_k exceeds moe_num_experts")
    _positive_int(config["moe_intermediate_size"], "moe_intermediate_size")
    _positive_float(config["moe_norm_min"], "moe_norm_min")
    shared = config["moe_num_shared_experts"]
    if type(shared) is not int or shared < 0:
        raise ValueError("ERNIE moe_num_shared_experts must be a nonnegative integer")
    count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
    start, end = config["moe_layer_start_index"], config["moe_layer_end_index"]
    step = _positive_int(config["moe_layer_interval"], "moe_layer_interval")
    if type(start) is not int or type(end) is not int or start < 0 or end < -1:
        raise ValueError("Invalid ERNIE MoE layer schedule")
    if end == -1:
        end = count - 1
    config["moe_layers"] = tuple(range(start, min(end + 1, count), step))
    # The MoE checkpoint fixes head width to hidden_size / num_attention_heads.
    config.pop("head_dim", None)
    return config
