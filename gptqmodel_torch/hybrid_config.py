# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for hybrid attention and state-space decoders."""

import math

from .dimensions import model_dimensions
from .model_config import _positive_int, mla_config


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
    if any(type(i) is not int or i < 0 or i >= config["layers_hidden"] for i in indices) or len(
        set(indices)
    ) != len(indices):
        raise ValueError("Invalid Bamba attention layer indices")
    schedule = [
        "full_attention" if i in indices else "linear_attention" for i in range(config["layers_hidden"])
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
    count = _positive_int(c.get("layers_hidden"), "layers_hidden")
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
        "vocab": 131072,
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
        layers_hidden=len(schedule),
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
    count = _positive_int(settings.get("layers_hidden"), "layers_hidden")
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
    layers = cfg["layers_hidden"]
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


def zamba2_config(config):
    config = model_dimensions(config)
    cfg = {
        "rms_norm_eps": 1e-5, "tie_word_embeddings": True, "hidden_act": "gelu", "adapter_rank": 128,
        "use_shared_attention_adapter": False, "use_mem_rope": False, "num_mem_blocks": 1, **config,
    }
    width = _positive_int(cfg.get("hidden_size"), "hidden_size")
    heads = _positive_int(cfg.get("num_attention_heads", 32), "num_attention_heads")
    count = _positive_int(cfg.get("layers_hidden"), "layers_hidden")
    memories = _positive_int(cfg["num_mem_blocks"], "num_mem_blocks")
    _positive_int(cfg["adapter_rank"], "adapter_rank")
    if (
        cfg.get("attention_hidden_size", 2 * width) != 2 * width or 2 * width % heads
        or cfg.get("hidden_mamba_act", "silu") != "silu" or cfg["hidden_act"] not in ("gelu", "silu")
        or cfg.get("sliding_window") is not None or cfg.get("attention_bias") or cfg.get("mlp_bias")
        or cfg.get("use_shared_mlp_adapter", True) is not True
    ):
        raise ValueError("Unsupported Zamba2 transformer memory or Mamba configuration")
    dim = 2 * width // heads
    if any(cfg.get(key) not in (None, dim) for key in ("attention_head_dim", "head_dim")):
        raise ValueError("Zamba2 attention heads must span the concatenated hidden width")
    schedule = cfg.pop("layer_types", None)
    if schedule is None:
        schedule = cfg.get("layers_block_type")
    if not isinstance(schedule, (tuple, list)) or len(schedule) != count or any(
        kind not in ("mamba", "linear_attention", "hybrid") for kind in schedule
    ):
        raise ValueError("Zamba2 requires a Mamba2 or hybrid designation for each layer")
    hybrid = tuple(i for i, kind in enumerate(schedule) if kind == "hybrid")
    declared_hybrids = cfg.get("hybrid_layer_ids")
    if (hybrid and len(hybrid) < memories) or (declared_hybrids is not None and (
        not isinstance(declared_hybrids, (list, tuple)) or tuple(declared_hybrids) != hybrid
    )):
        raise ValueError("Zamba2 memory owners must match the hybrid layer schedule")
    inner = width * _positive_int(cfg.get("mamba_expand", 2), "mamba_expand")
    mamba_heads = _positive_int(cfg.get("n_mamba_heads", 8), "n_mamba_heads")
    if inner % mamba_heads or cfg.get("mamba_headdim", inner // mamba_heads) != inner // mamba_heads:
        raise ValueError("Zamba2 SSM heads must span the Mamba2 inner width")
    kv_heads = cfg.get("num_key_value_heads")
    cfg.update(
        num_attention_heads=heads, head_dim=dim, attention_head_dim=dim,
        num_key_value_heads=heads if kv_heads is None else kv_heads,
        intermediate_size=cfg.get("intermediate_size") or 4 * width,
        memory_owners=hybrid[:memories], hybrid_ordinals={index: n for n, index in enumerate(hybrid)},
    )
    cfg["layers_block_type"] = schedule
    cfg.pop("mamba_settings", None)
    cfg["mamba_settings"] = dict(
        cfg, intermediate_size=inner, num_heads=mamba_heads, head_dim=inner // mamba_heads,
        state_size=_positive_int(cfg.get("mamba_d_state", 64), "mamba_d_state"),
        conv_kernel=_positive_int(cfg.get("mamba_d_conv", 4), "mamba_d_conv"),
        n_groups=cfg.get("mamba_ngroups", 1), chunk_size=cfg.get("chunk_size", 256),
        time_step_limit=(cfg.get("time_step_min", 0.001), math.inf), layer_norm_epsilon=1e-5,
        use_bias=cfg.get("add_bias_linear", False), use_conv_bias=cfg.get("use_conv_bias", True),
    )
    return cfg


def kimi_linear_config(config):
    if (
        config.get("use_attn_residuals") or config.get("attn_res_block_size") is not None
        or not config.get("mla_use_nope", True) or config.get("moe_router_activation_func", "sigmoid") != "sigmoid"
        or config.get("moe_layer_freq", 1) != 1 or config.get("use_grouped_topk", True) is not True
    ):
        raise ValueError("Standalone Kimi Linear requires the NoPE MLA and grouped sigmoid routing layout")
    settings = {
        "rms_norm_eps": 1e-5,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "q_lora_rank": None,
        "kv_lora_rank": 512,
        "n_routed_experts": config.get("num_experts", config.get("num_local_experts", 256)),
        "n_shared_experts": config.get("num_shared_experts", 1),
        "num_experts_per_tok": config.get("num_experts_per_token", 8),
        "first_k_dense_replace": 1,
        "moe_intermediate_size": 1024,
        "routed_scaling_factor": 2.446,
        "norm_topk_prob": config.get("moe_renormalize", True),
        "n_group": config.get("num_expert_group", 1),
        "topk_group": 1,
        "kimi_release_layout": False,
        **config,
    }
    for field in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "kv_lora_rank"):
        _positive_int(settings[field], field)
    if settings["q_lora_rank"] is not None:
        _positive_int(settings["q_lora_rank"], "q_lora_rank")
    # The release's generic head_dim is unrelated to either attention layout.
    settings["head_dim"] = settings["qk_rope_head_dim"]
    count = _positive_int(settings.get("layers_hidden"), "layers_hidden")
    linear = {
        "short_conv_kernel_size": settings.get("linear_conv_kernel_dim", 4),
        "head_dim": settings.get("linear_head_dim", 128),
        "num_heads": settings.get("linear_num_heads", 32),
        **(settings.get("linear_attn_config") or {}),
    }
    linear["num_kv_heads"] = linear["num_heads"]
    settings["linear_attn_config"] = linear
    if settings.get("layer_types") is None:
        full = linear.get("full_attn_layers")
        kda = linear.get("kda_layers")
        if full is not None or kda is not None:
            if full is None or kda is None or any(type(i) is not int for i in (*full, *kda)) or (
                sorted([*full, *kda]) != list(range(1, count + 1))
            ):
                raise ValueError("Kimi Linear one-based attention schedules must cover each layer once")
            settings["layer_types"] = ["full_attention" if i in full else "linear_attention" for i in range(1, count + 1)]
        else:
            settings["layer_types"] = [
                "full_attention" if i and i % 4 == 0 else "linear_attention" for i in range(count)
            ]
    schedule = settings.get("mlp_layer_types")
    if schedule is not None and (len(schedule) != count or any(kind not in ("dense", "sparse") for kind in schedule)):
        raise ValueError("mlp_layer_types must declare dense or sparse MLPs for each Kimi Linear layer")
    return mla_config(settings)


def solar_open2_config(config):
    settings = {
        "rms_norm_eps": 1e-5,
        "head_dim": 128,
        "num_key_value_heads": 8,
        "n_routed_experts": config.get("num_local_experts", 320),
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 0,
        "moe_intermediate_size": 1280,
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": True,
        "n_group": 1,
        "topk_group": 1,
        "use_rope": False,
        "use_gqa_gate": True,
        "use_gqa_gate_bias": False,
        "kda_gate_lower_bound": -5.0,
        "kda_allow_neg_eigval": True,
        **config,
    }
    for key in ("n_group", "topk_group"):
        if settings[key] is None:
            settings[key] = 1
    for key in ("use_rope", "use_qk_norm", "use_gqa_gate", "use_gqa_gate_bias"):
        if key in settings and type(settings[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    linear = {
        "short_conv_kernel_size": 4,
        "head_dim": settings["head_dim"],
        "num_heads": settings["num_attention_heads"],
        **(settings.get("linear_attn_config") or {}),
    }
    if linear.get("num_kv_heads") is None:
        linear["num_kv_heads"] = linear["num_heads"]
    settings["linear_attn_config"] = linear
    if settings.get("layer_types") is None:
        count = _positive_int(settings.get("layers_hidden"), "layers_hidden")
        full = settings.get("gqa_layers")
        if full is None:
            interval = _positive_int(settings.get("gqa_interval", 4), "gqa_interval")
            full = range(interval - 1, count, interval)
        if not isinstance(full, (list, tuple, range)) or any(type(i) is not int or not 0 <= i < count for i in full):
            raise ValueError("gqa_layers must contain valid zero-based layer indices")
        settings["layer_types"] = ["full_attention" if i in full else "linear_attention" for i in range(count)]
    return settings


_LARA_LAYER_PATTERN = ("linear_attention", "sliding_attention", "linear_attention", "full_attention", "sliding_attention")


def lara_mini_config(config):
    settings = {
        "vocab": 151936, "hidden_size": 1024, "layers_hidden": 34, "num_attention_heads": 16,
        "num_key_value_heads": 4, "head_dim": 128, "rms_norm_eps": 1e-6, "tie_word_embeddings": True,
        "sliding_window": 512, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_num_key_heads": 8, "linear_num_value_heads": 16,
        "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "num_experts": 128,
        "num_experts_per_tok": 4, "norm_topk_prob": True,
        **config,
    }
    count = _positive_int(settings["layers_hidden"], "layers_hidden")
    kinds = settings.get("layer_types")
    if kinds is None:
        kinds = [_LARA_LAYER_PATTERN[i % len(_LARA_LAYER_PATTERN)] for i in range(count)]
    if not isinstance(kinds, list) or len(kinds) != count or any(kind not in _LARA_LAYER_PATTERN for kind in kinds):
        raise ValueError("Lara Mini layer_types must declare linear, sliding, or full attention for every layer")
    if "sliding_attention" in kinds:
        _positive_int(settings["sliding_window"], "sliding_window")
    for name in (
        "linear_conv_kernel_dim", "linear_key_head_dim", "linear_value_head_dim", "linear_num_key_heads",
        "linear_num_value_heads", "moe_intermediate_size", "shared_expert_intermediate_size", "num_experts",
        "num_experts_per_tok",
    ):
        _positive_int(settings[name], name)
    if settings["linear_num_value_heads"] % settings["linear_num_key_heads"]:
        raise ValueError("Lara Mini DeltaNet value heads must be a multiple of its key heads")
    if settings["num_experts_per_tok"] > settings["num_experts"]:
        raise ValueError("Lara Mini num_experts_per_tok exceeds num_experts")
    if type(settings["norm_topk_prob"]) is not bool or settings.get("mlp_bias"):
        raise ValueError("Lara Mini requires a boolean norm_topk_prob and bias-free expert projections")

    settings.update(
        layer_types=kinds, intermediate_size=settings["moe_intermediate_size"], num_local_experts=settings["num_experts"],
    )
    return settings


def falcon_h1_config(config):
    if config.get("sliding_window") is not None:
        raise ValueError("Falcon-H1 requires full attention")
    config = {
        "rms_norm_eps": 1e-5, "num_key_value_heads": 8,
        "ssm_in_multiplier": 1.0, "mamba_norm_before_gate": True, "mamba_rms_norm": False,
        "key_multiplier": 1.0, "attention_in_multiplier": 1.0, "attention_out_multiplier": 1.0,
        "ssm_out_multiplier": 1.0, "embedding_multiplier": 1.0, "lm_head_multiplier": 1.0,
        **config,
    }
    width = config.get("mamba_d_ssm", 1024)
    if width is None:
        width = config.get("mamba_expand", 2) * config["hidden_size"]
    heads = _positive_int(config.get("mamba_n_heads", 128), "mamba_n_heads")
    head_dim = config.get("mamba_d_head", "auto")
    config["mamba_settings"] = {
        "hidden_size": config["hidden_size"],
        "model_type": config["model_type"],
        "quantization_config": config.get("quantization_config"),
        "intermediate_size": width,
        "num_heads": heads,
        "head_dim": width // heads if head_dim == "auto" else head_dim,
        "n_groups": config.get("mamba_n_groups", 1),
        "state_size": config.get("mamba_d_state", 256),
        "chunk_size": config.get("mamba_chunk_size", 256),
        "conv_kernel": config.get("mamba_d_conv", 4),
        "time_step_limit": config.get("time_step_limit", (0.0, math.inf)),
        "layer_norm_epsilon": config["rms_norm_eps"],
        "use_bias": config.get("mamba_proj_bias", False),
        "out_proj_bias": config.get("projectors_bias", False),
        "use_conv_bias": config.get("mamba_conv_bias", True),
    }
    config["ssm_multipliers"] = config.get("ssm_multipliers") or [1.0] * 5
    if len(config["ssm_multipliers"]) != 5:
        raise ValueError("Falcon-H1 requires five SSM multipliers")
    config["mlp_multipliers"] = config.get("mlp_multipliers") or [1.0, 1.0]
    return config
