# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for Hunyuan text decoders."""

from .activations import ACT2FN
from .hunyuan_layers import hunyuan_rope_parameters
from .model_config import _positive_int


def hunyuan_config(config):
    config = {"rms_norm_eps": 1e-5, "hidden_act": "silu", **config}
    if config["hidden_act"] not in ACT2FN or config.get("mlp_bias"):
        raise ValueError("Hunyuan requires a supported activation and bias-free MLP")
    if config.get("sliding_window") is not None:
        raise ValueError("Hunyuan requires full causal attention")
    if config.get("use_cla") or config.get("use_qk_norm") is False:
        raise ValueError("Hunyuan requires per-head query and key normalization and distinct layer KV projections")
    heads = _positive_int(config.get("num_attention_heads"), "num_attention_heads")
    width = _positive_int(config.get("hidden_size"), "hidden_size")
    head_dim = config.get("head_dim")
    head_dim = _positive_int(width // heads if head_dim is None else head_dim, "head_dim")
    parameters = config.get("rope_parameters")
    if parameters is None:
        parameters = config.get("rope_scaling")
    config["rope_parameters"] = hunyuan_rope_parameters(parameters, config.get("rope_theta", 10000), head_dim)
    return config


def hunyuan_moe_config(config):
    experts = _positive_int(config.get("num_experts", 1), "num_experts")
    layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
    top_k = config.get("moe_topk", 1)
    if type(top_k) is int:
        top_k = [top_k] * layers
    if not isinstance(top_k, list) or len(top_k) != layers or any(
        type(value) is not int or not 1 <= value <= experts for value in top_k
    ):
        raise ValueError("Hunyuan moe_topk must select a valid expert count for each layer")
    return {**config, "num_experts": experts, "moe_topk": top_k}
