# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for hybrid attention and state-space decoders."""

from .model_config import _positive_int


def jamba_config(config):
    cfg = {
        "attn_layer_offset": 4,
        "attn_layer_period": 8,
        "expert_layer_offset": 1,
        "expert_layer_period": 2,
        "num_experts": 16,
        "num_experts_per_tok": 2,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-6,
        "mamba_expand": 2,
        "mamba_d_state": 16,
        "mamba_d_conv": 4,
        "mamba_dt_rank": "auto",
        "mamba_proj_bias": False,
        "mamba_conv_bias": True,
        **config,
    }
    for name in ("attn", "expert"):
        period = _positive_int(cfg[name + "_layer_period"], name + "_layer_period")
        offset = cfg[name + "_layer_offset"]
        if type(offset) is not int or not 0 <= offset < period:
            raise ValueError(f"Invalid {name} layer offset")
    if cfg["mamba_dt_rank"] == "auto":
        cfg["mamba_dt_rank"] = (cfg["hidden_size"] + 15) // 16
    for key in (
        "mamba_expand",
        "mamba_d_state",
        "mamba_d_conv",
        "mamba_dt_rank",
        "num_experts",
        "num_experts_per_tok",
    ):
        _positive_int(cfg[key], key)
    cfg["num_local_experts"] = cfg["num_experts"]
    if cfg["num_experts_per_tok"] > cfg["num_experts"] or cfg.get("sliding_window") is not None:
        raise ValueError("Unsupported Jamba routing or sliding attention configuration")
    if cfg.get("attention_bias") or cfg.get("mlp_bias"):
        raise ValueError("Jamba requires bias-free attention and feed-forward projections")
    heads = _positive_int(cfg["num_attention_heads"], "num_attention_heads")
    if cfg.get("head_dim") not in (None, cfg["hidden_size"] // heads):
        raise ValueError("Jamba uses hidden_size // num_attention_heads for its attention head width")
    return cfg


def bamba_config(config):
    config = {"rms_norm_eps": 1e-5, "num_key_value_heads": 8, **config}
    indices = config.get("attn_layer_indices") or []
    if any(type(i) is not int or i < 0 or i >= config["num_hidden_layers"] for i in indices) or len(
        set(indices)
    ) != len(indices):
        raise ValueError("Invalid Bamba attention layer indices")
    schedule = [
        "full_attention" if i in indices else "linear_attention" for i in range(config["num_hidden_layers"])
    ]
    if (
        config.pop("layer_types", schedule) != schedule
        or config.get("sliding_window") is not None
        or config.get("qk_layernorm")
    ):
        raise ValueError("Unsupported Bamba layer configuration")
    return {**config, "attn_layer_indices": indices}


def granite_moe_hybrid_config(config):
    c = {
        "rms_norm_eps": 1e-6,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "shared_intermediate_size": 1024,
        **config,
    }
    count = _positive_int(c.get("num_hidden_layers"), "num_hidden_layers")
    schedule = c.pop("layer_types", None)
    if schedule is None:
        schedule = c.get("layers_block_type")
    if schedule is None:
        schedule = ["linear_attention"] * count
    types = {
        "mamba": "linear_attention",
        "attention": "full_attention",
        "linear_attention": "linear_attention",
        "full_attention": "full_attention",
    }
    if not isinstance(schedule, list) or len(schedule) != count or any(kind not in types for kind in schedule):
        raise ValueError("Invalid Granite hybrid layer schedule")
    for key in ("num_local_experts", "shared_intermediate_size"):
        if type(c[key]) is not int or c[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if (
        c["num_local_experts"]
        and _positive_int(c["num_experts_per_tok"], "num_experts_per_tok") > c["num_local_experts"]
    ):
        raise ValueError("Granite hybrid routing selects more experts than available")
    if c.get("position_embedding_type") not in (None, "nope", "rope") or c.get("mlp_bias"):
        raise ValueError("Unsupported Granite hybrid decoder configuration")
    return {**c, "layers_block_type": [types[kind] for kind in schedule]}
