# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint configuration for Liquid Foundation Models."""

from .model_config import _positive_float, _positive_int


def adjusted_ffn_width(width, multiplier, multiple):
    """Apply Liquid's two-thirds reduction before scaling and rounding up."""
    scaled = int((2 * width // 3) * multiplier)
    return (scaled + multiple - 1) // multiple * multiple


def lfm_tied_embeddings(config):
    return config.get("tie_embedding", config.get("tie_word_embeddings", True))


def lfm2_config(config):
    count = _positive_int(config.get("layers_hidden"), "layers_hidden")
    schedule = config.get("layer_types")
    if schedule is None:
        indices = config.get("full_attn_idxs")
        if indices is not None and (
            not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < count for i in indices)
        ):
            raise ValueError("Invalid LFM2 attention indices")
        attention = range(count) if indices is None else set(indices)
        schedule = ["full_attention" if index in attention else "conv" for index in range(count)]
    if (
        not isinstance(schedule, list)
        or len(schedule) != count
        or any(kind not in ("conv", "full_attention") for kind in schedule)
        or config.get("sliding_window") is not None
        or config.get("use_attention_gate")
        or config.get("use_sandwich_norm")
        or config.get("mlp_bias")
    ):
        raise ValueError("Invalid or unsupported LFM2 layer configuration")
    width = _positive_int(config.get("block_ff_dim", config.get("intermediate_size")), "intermediate_size")
    adjust = config.get("block_auto_adjust_ff_dim", True)
    bias = config.get("conv_bias", False)
    if type(adjust) is not bool or type(bias) is not bool:
        raise ValueError("LFM2 convolution bias and feed-forward adjustment must be booleans")
    if adjust:
        multiple = _positive_int(config.get("block_multiple_of", 256), "block_multiple_of")
        factor = _positive_float(config.get("block_ffn_dim_multiplier", 1.0), "block_ffn_dim_multiplier")
        width = adjusted_ffn_width(width, factor, multiple)
    normalized = {
        "rope_theta": 1e6,
        "use_sandwich_norm": False,
        "key_value_heads": 8,
        **config,
        "tie_word_embeddings": lfm_tied_embeddings(config),
        "rms_norm_eps": config.get("norm_eps", config.get("rms_norm_eps", 1e-5)),
        "layer_types": schedule,
        "intermediate_size": width,
        "conv_L_cache": _positive_int(config.get("conv_L_cache", 3), "conv_L_cache"),
        "conv_bias": bias,
        "block_auto_adjust_ff_dim": False,
    }
    for alias in ("block_ff_dim", "tie_embedding", "full_attn_idxs", "norm_eps"):
        normalized.pop(alias, None)
    return normalized


def lfm3_layer_types(layers_hidden):
    return [
        "full_attention" if i % 4 == 2 else "sliding_attention" if i > 0 and i % 4 == 0 else "conv"
        for i in range(layers_hidden)
    ]


def lfm3_default_rope_parameters():
    return {
        "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.5, "rope_theta": 1e6},
        "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
    }


def lfm3_config(config):
    settings = {
        "key_value_heads": 4, "sliding_window": 256, "head_dim": 128,
        "conv_L_cache": 7, "conv_bias": False, "use_attention_gate": True,
        "use_sandwich_norm": True, "tie_word_embeddings": True, **config,
        "rms_norm_eps": config.get("norm_eps", config.get("rms_norm_eps", 1e-5)),
    }
    count = _positive_int(settings.get("layers_hidden"), "layers_hidden")
    schedule = settings.get("layer_types")
    if schedule is None:
        schedule = lfm3_layer_types(count)
    if not isinstance(schedule, list) or len(schedule) != count or any(
        kind not in ("conv", "full_attention", "sliding_attention") for kind in schedule
    ):
        raise ValueError("LFM3 requires one convolution, full attention or sliding attention type per layer")
    if "sliding_attention" in schedule:
        _positive_int(settings["sliding_window"], "sliding_window")
    for option in ("conv_bias", "use_attention_gate", "use_sandwich_norm"):
        if type(settings[option]) is not bool:
            raise ValueError(f"{option} must be a boolean")
    if settings.get("mlp_bias"):
        raise ValueError("LFM3 requires bias-free feed-forward projections")
    _positive_int(settings["conv_L_cache"], "conv_L_cache")

    rotary = settings.get("rope_parameters")
    if rotary is None:
        rotary = lfm3_default_rope_parameters()
    if not isinstance(rotary, dict):
        raise ValueError("LFM3 requires rotary parameters by attention type")
    return {**settings, "layer_types": schedule, "rope_parameters": rotary}


def lfm2_moe_config(config):
    config = {
        "block_auto_adjust_ff_dim": False,
        "dense_layers": 2,
        "experts": 32,
        "experts_per_token": 4,
        "moe_intermediate_size": 1792,
        "use_expert_bias": True,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.0,
        **config,
    }
    count = _positive_int(config["experts"], "experts")
    top_k = _positive_int(config["experts_per_token"], "experts_per_token")
    layers = _positive_int(config.get("layers_hidden"), "layers_hidden")
    dense_layers = config["dense_layers"]
    if top_k > count or type(dense_layers) is not int or not 0 <= dense_layers <= layers:
        raise ValueError("Invalid LFM2 expert count or dense layer prefix")
    if type(config["use_expert_bias"]) is not bool or type(config["norm_topk_prob"]) is not bool:
        raise ValueError("LFM2 expert bias and probability normalization must be booleans")
    _positive_int(config["moe_intermediate_size"], "moe_intermediate_size")
    _positive_float(config["routed_scaling_factor"], "routed_scaling_factor")
    return config
