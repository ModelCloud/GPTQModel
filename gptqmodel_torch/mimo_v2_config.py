# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize MiMo V2 checkpoint schedules, dimensions, and rotary parameters."""

from .deepseek_config import _validate_groups
from .model_config import _positive_float, _positive_int


def _layer_schedule(config, key, legacy, types, default):
    count = config["num_hidden_layers"]
    choices = config.get(key)
    if choices is None:
        pattern = config.get(legacy)
        if pattern is not None:
            if not isinstance(pattern, list) or any(type(bit) is not int or bit not in (0, 1) for bit in pattern):
                raise ValueError(f"MiMo V2 requires binary {legacy} values")
            choices = [types[bit] for bit in pattern]
        else:
            choices = default
    if not isinstance(choices, list) or len(choices) != count or any(choice not in types for choice in choices):
        raise ValueError(f"MiMo V2 requires one supported {key} entry per layer")
    return choices


def _attention_dimensions(config, prefix):
    heads, kv_heads, head_dim, value_dim = (
        _positive_int(config.get(prefix + name, config[name]), prefix + name)
        for name in ("num_attention_heads", "num_key_value_heads", "head_dim", "v_head_dim")
    )
    if heads % kv_heads or head_dim % 2:
        raise ValueError("MiMo V2 requires whole query groups and even Q/K head widths")
    return heads, kv_heads, head_dim, value_dim


def mimo_v2_config(config):
    settings = {
        "num_attention_heads": 64, "num_key_value_heads": 4, "head_dim": 192, "v_head_dim": 128,
        "n_routed_experts": 256, "n_shared_experts": None, "moe_intermediate_size": 2048,
        "num_experts_per_tok": 8, "n_group": 1, "topk_group": 1, "norm_topk_prob": True,
        "attention_value_scale": 0.707, "add_swa_attention_sink_bias": True, "add_full_attention_sink_bias": False,
        "tie_word_embeddings": False, **config,
    }
    layers = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
    attention_types = ("full_attention", "sliding_attention")
    settings["layer_types"] = _layer_schedule(
        settings, "layer_types", "hybrid_layer_pattern", attention_types,
        [attention_types[int(i != 0 and (i + 1) % 6 != 0)] for i in range(layers)],
    )
    settings["mlp_layer_types"] = _layer_schedule(
        settings, "mlp_layer_types", "moe_layer_freq", ("dense", "sparse"), ["dense", *(["sparse"] * (layers - 1))],
    )
    dimensions = {
        kind: _attention_dimensions(settings, "swa_" if kind == "sliding_attention" else "")
        for kind in dict.fromkeys(settings["layer_types"])
    }
    settings["attention_dimensions"] = dimensions
    window = settings.get("sliding_window_size")
    # The release counts visible previous tokens. The runtime includes the query.
    settings["sliding_window"] = settings.get("sliding_window", 129) if window is None else _positive_int(window, "sliding_window_size") + 1
    settings.setdefault("rms_norm_eps", settings.get("layernorm_epsilon", 1e-5))
    settings["routed_scaling_factor"] = _positive_float(
        1.0 if settings.get("routed_scaling_factor") is None else settings["routed_scaling_factor"],
        "routed_scaling_factor",
    )
    if settings["attention_value_scale"] is not None:
        _positive_float(settings["attention_value_scale"], "attention_value_scale")
    if any(type(settings[key]) is not bool for key in (
        "norm_topk_prob", "add_full_attention_sink_bias", "add_swa_attention_sink_bias",
    )):
        raise ValueError("MiMo V2 router and sink flags must be boolean")
    if (
        settings.get("scoring_func", "sigmoid") != "sigmoid" or settings.get("topk_method", "noaux_tc") != "noaux_tc"
        or settings["n_shared_experts"] not in (None, 0) or settings.get("mlp_bias")
    ):
        raise ValueError("Unsupported MiMo V2 expert layout or router")
    if "sparse" in settings["mlp_layer_types"]:
        _positive_int(settings["n_routed_experts"], "n_routed_experts")
        _positive_int(settings["moe_intermediate_size"], "moe_intermediate_size")
        _validate_groups(settings)
    rotary = settings.get("rope_parameters")
    if rotary is None:
        rotary = {
            "full_attention": {"rope_theta": settings.get("rope_theta", 5_000_000)},
            "sliding_attention": {"rope_theta": settings.get("swa_rope_theta", 10_000)},
        }
    if not isinstance(rotary, dict):
        raise ValueError("MiMo V2 requires a rotary parameter dictionary")
    settings["rope_parameters"] = rotary
    for alias in ("hybrid_layer_pattern", "moe_layer_freq", "sliding_window_size", "layernorm_epsilon"):
        settings.pop(alias, None)
    return settings


def mimo_v2_fused_config(config):
    if config.get("attention_projection_layout") != "fused_qkv":
        raise ValueError("Standalone MiMo V2 requires fused_qkv attention projections")
    if config.get("layer_types") is None and config.get("hybrid_layer_pattern") is None:
        raise ValueError("Standalone MiMo V2 requires an explicit attention schedule")
    return mimo_v2_config({
        "num_attention_heads": 128, "num_key_value_heads": 8, "n_routed_experts": 384,
        "attention_value_scale": 0.612, "rope_theta": 10_000_000, **config,
    })
