# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize MiMo V2 checkpoint schedules, dimensions, and rotary parameters."""

from .deepseek_config import _validate_groups
from .expert_selection import ExpertSelectionConfig
from .mimo_projection import MiMoProjectionConfig
from .model_config import _positive_float, _positive_int


def _layer_schedule(config, key, legacy, types, default):
    count = config["layers_hidden"]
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


def mimo_expert_selection(count, groups, keep, top_k, normalize, scale):
    selection = ExpertSelectionConfig(
        1 if groups is None else groups, 1 if keep is None else keep, top_k, normalize,
        1.0 if scale is None else scale,
    )
    _validate_groups({"n_routed_experts": count, "expert_selection": selection})
    return selection


def mimo_v2_config(config):
    settings = {
        "attention_heads": 64, "key_value_heads": 4, "head_dim": 192, "v_head_dim": 128,
        "n_routed_experts": 256, "n_shared_experts": None, "moe_intermediate_size": 2048,
        "experts_per_token": 8, "n_group": 1, "topk_group": 1, "norm_topk_prob": True,
        "attention_value_scale": 0.707, "add_swa_attention_sink_bias": True, "add_full_attention_sink_bias": False,
        "tie_word_embeddings": False, **config,
    }
    layers = _positive_int(settings["layers_hidden"], "layers_hidden")
    attention_types = ("full_attention", "sliding_attention")
    settings["layer_types"] = _layer_schedule(
        settings, "layer_types", "hybrid_layer_pattern", attention_types,
        [attention_types[int(i != 0 and (i + 1) % 6 != 0)] for i in range(layers)],
    )
    settings["mlp_layer_types"] = _layer_schedule(
        settings, "mlp_layer_types", "moe_layer_freq", ("dense", "sparse"), ["dense", *(["sparse"] * (layers - 1))],
    )
    if "full_attention" in settings["layer_types"]:
        settings["full_attention"] = MiMoProjectionConfig.full_attention(settings)
    for kind in set(settings["layer_types"]):
        settings[kind].validate()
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
        selection = mimo_expert_selection(
            settings["n_routed_experts"], settings["n_group"], settings["topk_group"], settings["experts_per_token"],
            settings["norm_topk_prob"], settings["routed_scaling_factor"],
        )
        settings["n_group"], settings["topk_group"] = selection.groups, selection.selected_groups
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
        "attention_heads": 128, "key_value_heads": 8, "n_routed_experts": 384,
        "attention_value_scale": 0.612, "rope_theta": 10_000_000, **config,
    })
