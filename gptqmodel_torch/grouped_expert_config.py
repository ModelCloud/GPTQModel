# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for grouped-query expert decoders."""

from .deepseek_config import _validate_groups, expert_layer_config
from .model_config import _partial_rotary_width, _positive_float, _positive_int, attention_head_dim


def grouped_expert_config(settings, rotary_fraction):
    _validate_groups(settings)
    settings = expert_layer_config(settings)
    settings["head_dim"] = attention_head_dim(
        settings["head_dim"], _positive_int(settings["hidden_size"], "hidden_size"),
        _positive_int(settings["num_attention_heads"], "num_attention_heads"),
    )
    settings["rotary_width"] = _partial_rotary_width(settings, settings["head_dim"], rotary_fraction)
    return settings


def solar_open_config(config):
    settings = {
        "vocab_size": 196608, "hidden_size": 4096, "intermediate_size": 10240,
        "num_hidden_layers": 48, "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
        "rms_norm_eps": 1e-5, "rope_theta": 1e6, "moe_intermediate_size": 1280,
        "num_experts_per_tok": 8, "n_routed_experts": 128, "n_shared_experts": 1,
        "routed_scaling_factor": 1.0, "norm_topk_prob": True, "n_group": 1, "topk_group": 1,
        "first_k_dense_replace": 0, **config,
    }
    if settings.get("sliding_window") is not None:
        raise ValueError("Solar Open requires full causal attention")
    if settings["first_k_dense_replace"] != 0 or any(
        layer != "sparse" for layer in settings.get("mlp_layer_types") or ()
    ):
        raise ValueError("Solar Open requires routed experts in every layer")
    return grouped_expert_config(settings, 1.0)


def sarvam_config(config):
    if config.get("model_type") != "sarvam_moe" or config.get("architectures") not in (
        None, [], ["Glm4MoeForCausalLM"], ["SarvamMoEForCausalLM"]
    ):
        raise ValueError("Expected a SarvamMoEForCausalLM checkpoint")
    settings = {
        "vocab_size": 262144, "intermediate_size": 8192, "num_hidden_layers": 19,
        "num_attention_heads": 64, "num_key_value_heads": 4, "head_dim": 64,
        "rope_theta": 8000000.0, "partial_rotary_factor": 1.0, "rms_norm_eps": 1e-6,
        "num_experts_per_tok": 6, "routed_scaling_factor": 2.5, "moe_intermediate_size": 1024,
        "use_qk_norm": True, "num_mtp_layers": 0, **config,
        "model_type": "glm4_moe", "architectures": ["Glm4MoeForCausalLM"],
    }
    for alias, target in (("num_experts", "n_routed_experts"), ("num_shared_experts", "n_shared_experts"),
                          ("use_qkv_bias", "attention_bias")):
        if alias in config:
            if target in config and config[alias] != config[target]:
                raise ValueError(f"Conflicting Sarvam MoE settings {alias} and {target}")
            settings[target] = settings.pop(alias)
    shared_width = settings.get("n_shared_experts", 1) * settings["moe_intermediate_size"]
    if (settings.get("moe_shared_expert_intermediate_size", shared_width) != shared_width
            or settings.get("score_function", "sigmoid") != "sigmoid"
            or not settings.get("moe_router_enable_expert_bias", True)
            or not settings.get("use_rmsnorm", True) or settings.get("use_bias", False)):
        raise ValueError("Unsupported Sarvam MoE expert, normalization or bias configuration")
    return settings


def _validate_schedule(settings, count, family):
    schedule = settings.get("mlp_layer_types")
    if schedule is not None and (
        not isinstance(schedule, list) or len(schedule) != count or any(kind not in ("dense", "sparse") for kind in schedule)
    ):
        raise ValueError(f"{family} requires a dense or sparse MLP type for every layer")


def hy_v3_config(config):
    settings = {
        "vocab_size": 120832, "hidden_size": 4096, "intermediate_size": 13312,
        "num_hidden_layers": 80, "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
        "enable_moe_fp32_combine": False, "enable_lm_head_fp32": False,
        "max_position_embeddings": 131072, "rms_norm_eps": 1e-5, "rope_theta": 11158840.0,
        "moe_intermediate_size": 1536, "num_experts_per_tok": 8, "first_k_dense_replace": 1,
        **config,
        "n_routed_experts": config.get("num_experts", config.get("num_local_experts", config.get("n_routed_experts", 192))),
        "n_shared_experts": config.get("num_shared_experts", config.get("n_shared_experts", 1)),
        "norm_topk_prob": config.get("route_norm", config.get("norm_topk_prob", True)),
        "routed_scaling_factor": config.get("router_scaling_factor", config.get("routed_scaling_factor", 2.826)),
        "n_group": 1, "topk_group": 1,
    }
    count = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
    _positive_int(settings["n_routed_experts"], "num_experts")
    _positive_int(settings["moe_intermediate_size"], "moe_intermediate_size")
    _positive_float(settings["routed_scaling_factor"], "router_scaling_factor")
    if settings.get("expert_hidden_dim", settings["moe_intermediate_size"]) != settings["moe_intermediate_size"]:
        raise ValueError("Conflicting Hy3 expert widths")
    for flag in ("qk_norm", "moe_router_enable_expert_bias", "moe_router_use_sigmoid"):
        if settings.get(flag, True) is not True:
            raise ValueError(f"Hy3 requires {flag}")
    for flag in ("route_norm", "enable_moe_fp32_combine", "enable_lm_head_fp32"):
        if flag in settings and type(settings[flag]) is not bool:
            raise ValueError(f"{flag} must be a boolean")
    for field in ("n_shared_experts", "num_nextn_predict_layers", "first_k_dense_replace"):
        value = settings.get(field, 0)
        if type(value) is not int or value < 0:
            raise ValueError(f"{field} must be a nonnegative integer")
    _validate_schedule(settings, count, "Hy3")
    if settings.get("layer_types") is None:
        settings["layer_types"] = ["full_attention"] * count
    if settings["enable_lm_head_fp32"] and settings.get("tie_word_embeddings"):
        raise ValueError("Hy3 requires an untied FP32 LM head")
    for alias in ("num_experts", "num_local_experts", "num_shared_experts", "route_norm", "router_scaling_factor"):
        settings.pop(alias, None)
    return grouped_expert_config(settings, 1.0)


def minicpm5_moe_config(config):
    settings = {
        "vocab_size": 130560, "hidden_size": 2048, "intermediate_size": 8192,
        "num_hidden_layers": 28, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
        "max_position_embeddings": 524288, "rope_theta": 5e6, "rms_norm_eps": 1e-6,
        "moe_intermediate_size": 512, "num_experts_per_tok": 16, "n_routed_experts": 160,
        "n_shared_experts": 1, "n_group": 1, "topk_group": 1, "norm_topk_prob": True,
        "routed_scaling_factor": 3.66, "first_k_dense_replace": 1, "num_nextn_predict_layers": 0,
        "tie_word_embeddings": False, **config,
    }
    architectures = config.get("architectures")
    if architectures == ["MiniCPM5MoeForCausalLM"]:
        settings["architectures"] = ["MiniCPM5MoEForCausalLM"]
    count = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
    if settings.get("use_gated_attention", True) is not True or settings.get("sliding_window") is not None:
        raise ValueError("MiniCPM5 MoE requires output-gated full causal attention")
    _validate_schedule(settings, count, "MiniCPM5 MoE")
    if settings.get("mlp_layer_types") is None:
        dense = settings["first_k_dense_replace"]
        if type(dense) is not int or not 0 <= dense <= count:
            raise ValueError("Invalid MiniCPM5 MoE dense prefix")
    return grouped_expert_config(settings, 1.0)


def mixtral_config(config):
    config = dict(config)
    config.setdefault("num_local_experts", 8)
    config.setdefault("num_experts_per_tok", 2)
    config.setdefault("rms_norm_eps", 1e-5)
    config.setdefault("rope_theta", 1000000.0)
    config.setdefault("num_key_value_heads", 8)
    count = _positive_int(config["num_local_experts"], "num_local_experts")
    top_k = _positive_int(config["num_experts_per_tok"], "num_experts_per_tok")
    if top_k > count:
        raise ValueError("num_experts_per_tok exceeds num_local_experts")
    if config.get("attention_bias") or config.get("mlp_bias"):
        raise ValueError("Mixtral requires bias-free attention and expert projections")
    return config


def afmoe_config(config):
    config = {
        "num_attention_heads": 16, "head_dim": 128, "num_dense_layers": 1, "rms_norm_eps": 1e-5,
        "num_experts": 64, "num_experts_per_tok": 6, "num_shared_experts": 2, "moe_intermediate_size": 1408,
        "global_attn_every_n_layers": 4, "sliding_window": 1024, "mup_enabled": False,
        "score_func": "sigmoid", "route_norm": True, "route_scale": 1.0, **config,
    }
    layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
    if config.get("layer_types") is None:
        period = _positive_int(config["global_attn_every_n_layers"], "global_attn_every_n_layers")
        config["layer_types"] = [
            "full_attention" if (index + 1) % period == 0 else "sliding_attention" for index in range(layers)
        ]
    dense = config["num_dense_layers"]
    if type(dense) is not int or not 0 <= dense <= layers:
        raise ValueError("num_dense_layers must be between zero and num_hidden_layers")
    if config.get("mlp_bias") or type(config["mup_enabled"]) is not bool:
        raise ValueError("AFMoE requires bias-free MLP projections and a boolean mup_enabled")
    if dense < layers:
        count = _positive_int(config["num_experts"], "num_experts")
        if _positive_int(config["num_experts_per_tok"], "num_experts_per_tok") > count:
            raise ValueError("num_experts_per_tok exceeds num_experts")
        _positive_int(config["moe_intermediate_size"], "moe_intermediate_size")
        shared = config["num_shared_experts"]
        if type(shared) is not int or shared < 0:
            raise ValueError("num_shared_experts must be a nonnegative integer")
        if config["score_func"] not in ("sigmoid", "softmax") or type(config["route_norm"]) is not bool:
            raise ValueError("AFMoE requires sigmoid or softmax routing and a boolean route_norm")
        _positive_float(config["route_scale"], "route_scale")
        if any(config.get(key, 1) != 1 for key in ("num_expert_groups", "num_limited_groups", "n_group", "topk_group")):
            raise ValueError("Grouped AFMoE expert routing is unsupported")
    return config


def aria_text_config(config):
    config = {
        "intermediate_size": 4096, "rope_theta": 10000.0, "rms_norm_eps": 1e-6,
        "moe_num_experts": 8, "moe_topk": 2, "moe_num_shared_experts": 2, **config,
    }
    config["num_local_experts"] = _positive_int(config["moe_num_experts"], "moe_num_experts")
    config["num_experts_per_tok"] = _positive_int(config["moe_topk"], "moe_topk")
    config.setdefault("reduce_experts_in_slot_order", False)
    if config["num_experts_per_tok"] > config["num_local_experts"]:
        raise ValueError("moe_topk exceeds moe_num_experts")
    _positive_int(config["moe_num_shared_experts"], "moe_num_shared_experts")
    return config


def normalize_jetmoe_config(config):
    """Resolve the original base and chat spellings before applying model defaults."""
    normalized = dict(config)
    for field, aliases in (
        ("hidden_size", ("n_embd",)),
        ("intermediate_size", ("ffn_hidden_size",)),
        ("num_hidden_layers", ("num_layers", "n_layer")),
        ("num_key_value_heads", ("n_head",)),
        ("num_local_experts", ("moe_num_experts",)),
        ("num_experts_per_tok", ("moe_top_k",)),
        ("max_position_embeddings", ("n_positions",)),
        ("rms_norm_eps", ("layer_norm_epsilon",)),
    ):
        for alias in aliases:
            if alias not in normalized:
                continue
            value = normalized.pop(alias)
            if normalized.setdefault(field, value) != value:
                raise ValueError(f"Conflicting JetMoE config fields {field} and {alias}")
    return normalized


def jetmoe_config(config):
    options = {
        "hidden_size": 2048, "intermediate_size": 5632, "num_hidden_layers": 12, "num_key_value_heads": 16,
        "kv_channels": 128, "num_local_experts": 8, "num_experts_per_tok": 2, "max_position_embeddings": 4096,
        "tie_word_embeddings": True, **normalize_jetmoe_config(config),
    }
    count = _positive_int(options["num_local_experts"], "num_local_experts")
    top_k = _positive_int(options["num_experts_per_tok"], "num_experts_per_tok")
    heads = _positive_int(options["num_key_value_heads"], "num_key_value_heads") * top_k
    if (
        top_k > count or options.setdefault("num_attention_heads", heads) != heads
        or options.setdefault("head_dim", options["kv_channels"]) != options["kv_channels"]
        or options.get("activation_function", "silu") != "silu"
        or options.get("glu", True) is not True or options.get("bias", True) is not True
        or options.get("rotary_percent", 1.0) != 1.0 or options.get("sliding_window") is not None
        or options.get("attention_bias") or options.get("mlp_bias")
    ):
        raise ValueError("Expected JetMoE full attention, four expert banks, GLU and shared output biases")
    if options.get("architectures") == ["JetMoeForCausalLM"]:
        options["architectures"] = ["JetMoEForCausalLM"]
    return options
