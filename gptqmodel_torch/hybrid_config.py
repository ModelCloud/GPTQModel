# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for hybrid attention and state-space decoders."""

import math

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


def nemotron_h_config(config):
    cfg = {
        "vocab_size": 131072,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 21504,
        "ssm_state_size": 128,
        "mamba_num_heads": 128,
        "mamba_head_dim": 64,
        "n_groups": 8,
        "conv_kernel": 4,
        "chunk_size": 128,
        "layer_norm_epsilon": 1e-5,
        "mlp_bias": False,
        "time_step_limit": (0.0, math.inf),
        "use_conv_bias": True,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.0,
        "moe_intermediate_size": 7688,
        "moe_shared_expert_intermediate_size": 7688,
    }
    cfg.update(config)
    for old, new in (
        ("mamba_n_groups", "n_groups"),
        ("mamba_d_conv", "conv_kernel"),
        ("mamba_dt_limit", "time_step_limit"),
        ("mamba_conv_bias", "use_conv_bias"),
        ("mamba_chunk_size", "chunk_size"),
    ):
        if old in cfg:
            cfg[new] = cfg[old]
    aliases = {
        "M": "linear_attention",
        "E": "moe",
        "*": "full_attention",
        "-": "mlp",
        "mamba": "linear_attention",
        "attention": "full_attention",
    }
    schedule = cfg.pop("layer_types", None)
    if schedule is None:
        schedule = cfg.get("layers_block_type")
    if schedule is None:
        schedule = cfg.get("hybrid_override_pattern", "ME*-")
    if not isinstance(schedule, (str, list, tuple)):
        raise ValueError("Invalid Nemotron-H layer schedule")
    schedule = [aliases.get(kind, kind) for kind in schedule]
    if not schedule or set(schedule) - {"linear_attention", "full_attention", "mlp", "moe"}:
        raise ValueError("Invalid Nemotron-H layer schedule")
    if (
        cfg.get("sliding_window")
        or cfg.get("num_nextn_predict_layers")
        or cfg.get("mamba_hidden_act", "silu") != "silu"
    ):
        raise ValueError(
            "Nemotron-H standalone requires full attention, SiLU SSM and a checkpoint without MTP blocks"
        )
    return dict(
        cfg,
        num_hidden_layers=len(schedule),
        layers_block_type=schedule,
        rms_norm_eps=cfg["layer_norm_epsilon"],
        head_dim=cfg.get("head_dim", cfg.get("attention_head_dim", 128)),
        attention_bias=cfg.get("use_bias", False),
    )


def olmo_hybrid_config(config):
    settings = {
        "rms_norm_eps": 1e-6, "linear_allow_neg_eigval": True, "linear_conv_kernel_dim": 4,
        "linear_a_log_min": 0.0, "linear_a_log_max": 16.0, **config,
    }
    width = _positive_int(settings.get("hidden_size"), "hidden_size")
    heads = _positive_int(settings.get("num_attention_heads"), "num_attention_heads")
    count = _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers")
    kinds = settings.get("layer_types")
    if kinds is None:
        kinds = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(count)]
        if "full_attention" not in kinds:
            kinds[-1] = "full_attention"
    if not isinstance(kinds, list) or len(kinds) != count or set(kinds) != {"full_attention", "linear_attention"}:
        raise ValueError("Olmo Hybrid requires full and linear attention in layer_types")
    settings["layer_types"] = kinds
    defaults = {"linear_num_key_heads": heads, "linear_num_value_heads": heads}
    for name, value in defaults.items():
        if settings.get(name) is None:
            settings[name] = value
        _positive_int(settings[name], name)
    key_heads, value_heads = settings["linear_num_key_heads"], settings["linear_num_value_heads"]
    if settings.get("linear_key_head_dim") is None:
        settings["linear_key_head_dim"] = 3 * width // (4 * key_heads)
    if settings.get("linear_value_head_dim") is None:
        settings["linear_value_head_dim"] = 2 * settings["linear_key_head_dim"]
    for name in ("linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim"):
        _positive_int(settings[name], name)
    low, high = settings["linear_a_log_min"], settings["linear_a_log_max"]
    if (value_heads % key_heads or type(settings["linear_allow_neg_eigval"]) is not bool
            or any(type(bound) not in (int, float) or not math.isfinite(bound) for bound in (low, high))
            or not 0 <= low < high or config.get("sliding_window") is not None or config.get("mlp_bias")):
        raise ValueError("Unsupported Olmo Hybrid recurrent or attention settings")
    return settings


def zamba_config(config):
    cfg = {
        "mamba_expand": 2, "n_mamba_heads": 2, "mamba_d_state": 16, "mamba_d_conv": 4,
        "mamba_proj_bias": False, "mamba_conv_bias": True,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": True,
        "num_key_value_heads": 16,
        "hidden_act": "gelu",
        **config,
    }
    if (
        cfg.get("num_mem_blocks", 1) != 1
        or cfg.get("use_mem_rope")
        or cfg.get("mlp_bias")
        or cfg.get("attention_bias")
    ):
        raise ValueError("Zamba requires one shared bias-free non-rotary transformer block")
    size = cfg["hidden_size"]
    heads = _positive_int(cfg["num_attention_heads"], "num_attention_heads")
    if cfg.get("attention_hidden_size") not in (None, 2 * size) or cfg.get("hidden_mamba_act", "silu") != "silu":
        raise ValueError("Unsupported Zamba memory or Mamba activation configuration")
    if cfg.get("sliding_window") is not None or cfg["hidden_act"] not in ("silu", "gelu"):
        raise ValueError("Unsupported Zamba attention window or MLP activation")
    cfg["attention_head_dim"] = cfg.get("attention_head_dim") or cfg.get("head_dim") or 2 * size // heads
    cfg["head_dim"] = cfg["attention_head_dim"]
    if cfg.get("mamba_dt_rank", "auto") == "auto":
        cfg["mamba_dt_rank"] = (size + 15) // 16
    layers = cfg["num_hidden_layers"]
    schedule = cfg.pop("layer_types", None) or cfg.get("layers_block_type")
    if schedule is None:
        period = _positive_int(cfg.get("attn_layer_period", 6), "attn_layer_period")
        offset = cfg.get("attn_layer_offset", 4)
        schedule = [
            "hybrid" if i == 2 or (i >= 3 and (i - 3) % period == offset) else "mamba" for i in range(layers)
        ]
    if len(schedule) != layers or set(schedule) - {"mamba", "linear_attention", "hybrid"}:
        raise ValueError("Invalid Zamba layer schedule")
    cfg["layers_block_type"] = schedule
    cfg["memory_owners"] = tuple(i for i, t in enumerate(schedule) if t == "hybrid")[:1]
    return cfg
