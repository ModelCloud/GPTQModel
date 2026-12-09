# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bailing checkpoint routing, layer schedules and release profiles."""

import math

from .model_config import _positive_int, mla_config


def recurrent_schedule(period, count):
    last_group_end = count // period * period
    return tuple(index < last_group_end and (index + 1) % period != 0 for index in range(count))


def _validate_routing(config):
    count = _positive_int(config["num_experts"], "num_experts")
    selected = _positive_int(config["num_experts_per_tok"], "num_experts_per_tok")
    inner = _positive_int(config["moe_intermediate_size"], "moe_intermediate_size")
    shared = config["num_shared_experts"]
    if shared is not None and (type(shared) is not int or shared < 0):
        raise ValueError("num_shared_experts must be null or a nonnegative integer")
    shared_width = (shared or 0) * inner
    if config.setdefault("moe_shared_expert_intermediate_size", shared_width) != shared_width:
        raise ValueError("Inconsistent Bailing shared expert width")
    if selected > count:
        raise ValueError("num_experts_per_tok exceeds num_experts")
    if config["legacy_gqa"]:
        return
    groups = _positive_int(config["n_group"], "n_group")
    keep = _positive_int(config["topk_group"], "topk_group")
    if count % groups or count // groups < 2 or keep > groups or selected > keep * (count // groups):
        raise ValueError("Invalid Bailing expert group sizes")
    if config.get("score_function", "sigmoid") != "sigmoid" or not config.get("moe_router_enable_expert_bias", True):
        raise ValueError("Bailing 2.0 requires sigmoid routing with correction bias")


def _profile(config):
    fields = ("hidden_size", "num_hidden_layers", "num_attention_heads", "layer_group_size",
              "first_k_dense_replace", "moe_intermediate_size", "q_lora_rank")
    released = {
        (2560, 42, 32, 6, 2, 768, None): "3.0",
        (4096, 72, 64, 8, 4, 1280, 1536): "3.1",
    }.get(tuple(config.get(field) for field in fields))
    explicit = config.get("bailing_v3_profile")
    if explicit is not None:
        if explicit not in ("3.0", "3.1") or (released is not None and released != explicit):
            raise ValueError("Invalid Bailing v3 clipping profile for this checkpoint geometry")
        return explicit
    if released is None:
        raise ValueError("Ambiguous Bailing v3 geometry; set bailing_v3_profile to '3.0' or '3.1'")
    return released


def _limits(config, key, count, profile):
    values = config.get(key)
    if profile == "3.0" or values is None:
        return (None,) * count
    if not isinstance(values, (tuple, list)) or len(values) != count or any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values
    ):
        raise ValueError(f"{key} must declare one finite nonnegative limit per layer")
    return tuple(value or None for value in values)


def bailing_v3_config(config):
    profile = _profile(config)
    settings = {
        "head_dim": 128, "rms_norm_eps": 1e-6, "rope_theta": 6000000, "kv_lora_rank": 512,
        "q_lora_rank": None, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
        "layer_group_size": 6, "short_conv_kernel_size": 4, "first_k_dense_replace": 2,
        "n_group": 8, "topk_group": 4, "num_experts": 512, "num_experts_per_tok": 8,
        "num_shared_experts": 1, "moe_intermediate_size": 768, "routed_scaling_factor": 2.5,
        "norm_topk_prob": True, "kda_lower_bound": -5.0, "kda_safe_gate": True,
        "gated_attention_proj_granularity_type": "head_wise", "num_nextn_predict_layers": 0,
        "rope_interleave": True, **config, "architectures": None, "legacy_gqa": False, "kda_use_full_proj": True,
    }
    count = _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers")
    heads = _positive_int(settings.get("num_attention_heads"), "num_attention_heads")
    period = _positive_int(settings["layer_group_size"], "layer_group_size")
    for key in ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "short_conv_kernel_size"):
        _positive_int(settings[key], key)
    if settings["q_lora_rank"] is not None:
        _positive_int(settings["q_lora_rank"], "q_lora_rank")
    first, mtp = settings["first_k_dense_replace"], settings["num_nextn_predict_layers"]
    if type(first) is not int or not 0 <= first <= count or type(mtp) is not int or not 0 <= mtp <= 1:
        raise ValueError("Invalid Bailing v3 dense or auxiliary layer count")
    if (
        not settings.get("no_kda_lora", True) or settings.get("use_kda_lora", False)
        or settings["kda_safe_gate"] is not True or settings.get("num_key_value_heads", heads) != heads
        or settings.get("sliding_window") is not None or settings["qk_rope_head_dim"] % 2
        or settings["gated_attention_proj_granularity_type"] not in (None, "head_wise", "element_wise")
        or any(settings.get(key) for key in ("use_nGPT", "value_norm", "up_proj_norm", "use_mla_nope",
                                           "attention_bias", "use_bias", "use_qkv_bias", "mlp_bias", "scale_router_input"))
    ):
        raise ValueError("Unsupported Bailing v3 KDA or MLA configuration")
    bound = settings["kda_lower_bound"]
    if type(bound) not in (int, float) or not math.isfinite(bound) or bound >= 0:
        raise ValueError("Bailing v3 KDA requires a finite negative safe gate bound")
    settings.update(
        kda_gate_lower_bound=bound,
        linear_attn_config={
            "num_heads": heads, "num_kv_heads": heads, "head_dim": _positive_int(settings["head_dim"], "head_dim"),
            "short_conv_kernel_size": settings["short_conv_kernel_size"],
        },
        routed_limits=_limits(settings, "expert_swiglu_limit_list", count, profile),
        shared_limits=_limits(settings, "share_expert_swiglu_limit_list", count, profile),
    )
    layer_types = settings.pop("layer_types", None)
    recurrent = recurrent_schedule(period, count)
    if layer_types is not None and layer_types != ["linear_attention" if flag else "full_attention" for flag in recurrent]:
        raise ValueError("Bailing v3 requires its published periodic KDA and MLA schedule")
    _validate_routing(settings)
    settings["recurrent_layers"] = recurrent
    return mla_config(settings), profile
