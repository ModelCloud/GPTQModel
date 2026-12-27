# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize dense and expert schedules for DeepSeek-style decoder layers."""

from dataclasses import replace
from types import SimpleNamespace

from .expert_selection import ExpertSelectionConfig, PackedV2ExpertSelectionConfig, packed_selection
from .model_config import _positive_int, _rope_config, attention_head_dim, mla_config


def expert_layer_config(config):
    count = _positive_int(config.get("layers_hidden"), "layers_hidden")
    schedule = config.get("mlp_layer_types")
    if config["model_type"] == "deepseek_v2" or not schedule:
        first = config["first_k_dense_replace"]
        frequency = config.get("moe_layer_freq", 1) if config["model_type"] == "deepseek_v2" else 1
        schedule = ["sparse" if i >= first and i % frequency == 0 else "dense" for i in range(count)]
    return {"rms_norm_eps": 1e-6, **config, "mlp_layer_types": schedule}


def _validate_groups(settings, v2=False):
    count = settings["n_routed_experts"]
    if count is not None:
        _positive_int(count, "n_routed_experts")
        selection = packed_selection(settings)
        top_k = _positive_int(selection.experts_per_token, "experts_per_token")
        if top_k > count:
            raise ValueError("num_experts_per_tok exceeds n_routed_experts")
        if not v2 or settings.get("topk_method") == "group_limited_greedy":
            groups = _positive_int(selection.groups, "n_group")
            keep = _positive_int(selection.selected_groups, "topk_group")
            if (
                count % groups
                or keep > groups
                or top_k > keep * (count // groups)
                or (not v2 and count // groups < 2)
            ):
                raise ValueError("Invalid DeepSeek expert group sizes")


def deepseek_config(config, family):
    v2 = family == "deepseek_v2"
    settings = {
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "n_routed_experts": 64 if v2 else 256,
        "n_shared_experts": 2 if v2 else 1,
        "first_k_dense_replace": 0 if v2 else 3,
        "moe_intermediate_size": 1407 if v2 else 2048,
        **config,
    }
    if "expert_selection" not in settings:
        # Related architectures can reuse this builder with their own flat routing schema.
        defaults = (PackedV2ExpertSelectionConfig() if v2 else ExpertSelectionConfig()).to_checkpoint()
        defaults["experts_per_token"] = defaults.pop("num_experts_per_tok")
        settings = {**defaults, **settings}
    selection = packed_selection(settings)
    if (
        "kimi_k2" in (family, config.get("source_model_type"))
        and selection.groups != selection.selected_groups
    ):
        raise ValueError("Kimi-K2 requires n_group == topk_group")
    if config.get("sliding_window") is not None:
        raise ValueError("DeepSeek MLA requires full causal attention")
    if type(settings.get("use_mla", True)) is not bool or (not v2 and not settings.get("use_mla", True)):
        raise ValueError("Only DeepSeek V2 can use grouped-query attention")
    corrected = False
    if v2:
        method = settings.get("topk_method", "greedy")
        corrected = method == "noaux_tc"
        expected_score = "sigmoid" if corrected else "softmax"
        if (
            settings.get("ep_size", 1) != 1 or settings.get("scoring_func", "softmax") != expected_score
            or method not in ("greedy", "group_limited_greedy", "noaux_tc")
        ):
            raise ValueError("Unsupported DeepSeek V2 expert routing")
        _positive_int(settings.get("moe_layer_freq", 1), "moe_layer_freq")
    _validate_groups(settings, v2 and not corrected)
    if corrected and selection.experts_per_token == 1:
        if "expert_selection" in settings:
            settings["expert_selection"] = replace(selection, normalize_weights=False)
        else:
            settings["norm_topk_prob"] = False
    if v2 and not settings.get("use_mla", True):
        width = _positive_int(settings.get("hidden_size"), "hidden_size")
        heads = _positive_int(settings.get("attention_heads"), "attention_heads")
        settings["head_dim"] = attention_head_dim(None, width, heads)
        return expert_layer_config(settings)
    settings["head_dim"] = settings["qk_rope_head_dim"]
    return mla_config(expert_layer_config(settings))


def deepseek_v4_config(config):
    settings = {
        "hidden_size": 4096,
        "head_dim": 512,
        "q_lora_rank": 1024,
        "attention_heads": 64,
        "layers_hidden": 43,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "rms_norm_eps": 1e-6,
        "attention_bias": False,
        "mlp_bias": False,
        "o_groups": 8,
        "o_lora_rank": 1024,
        "scoring_func": "sqrtsoftplus",
        "swiglu_limit": 10.0,
        "hidden_act": "silu",
        "n_shared_experts": 1,
        "n_routed_experts": 256,
        "experts_per_token": 6,
        "routed_scaling_factor": 1.5,
        "moe_intermediate_size": 2048,
        "index_head_dim": 128,
        "index_n_heads": 64,
        "index_topk": 512,
        "sliding_window": 128,
        "attention_dropout": 0.0,
        "max_position_embeddings": 1048576,
        "compress_rates": {"compressed_sparse_attention": 4, "heavily_compressed_attention": 128},
        "layer_types": None, "mlp_layer_types": None, "rope_parameters": None,
        **config,
    }
    cfg = SimpleNamespace(**settings)
    depth = cfg.layers_hidden
    if cfg.model_type != "deepseek_v4" or config.get("architectures") not in (None, ["DeepseekV4ForCausalLM"]):
        raise ValueError("Expected a DeepseekV4ForCausalLM checkpoint")
    if not cfg.layer_types:
        ratios = config.get("compress_ratios", ([128] * 2 + [128, 4] * depth))[:depth]
        cfg.layer_types = [
            {0: "sliding_attention", 4: "compressed_sparse_attention", 128: "heavily_compressed_attention"}[ratio]
            for ratio in ratios
        ]
    if not cfg.mlp_layer_types:
        cfg.mlp_layer_types = ["hash_moe" if i < config.get("hash_layers", 3) else "moe" for i in range(depth)]
    cfg.qk_rope_head_dim = config.get(
        "qk_rope_head_dim", int(cfg.head_dim * (config.get("partial_rotary_factor") or 0.125))
    )
    if not cfg.qk_rope_head_dim or cfg.qk_rope_head_dim % 2:
        raise ValueError("DeepSeek V4 requires a positive even rotary width")
    if not cfg.rope_parameters or "main" not in cfg.rope_parameters:
        main = {"rope_type": "default", "rope_theta": config.get("rope_theta", 10000)}
        compress = dict(
            config.get("rope_scaling") or config.get("rope_parameters") or {},
            rope_theta=config.get("compress_rope_theta", 160000),
        )
        if compress.get("rope_type", compress.get("type")) == "yarn":
            compress.setdefault("attention_factor", 1.0)
        cfg.rope_parameters = {"main": main, "compress": compress}
    cfg.rotary_recipes = {}
    for key, params in cfg.rope_parameters.items():
        params = dict(params)
        params.pop("partial_rotary_factor", None)
        cfg.rotary_recipes[key] = _rope_config(
            {
                "model_type": "deepseek_v3",
                "rope_parameters": params,
                "max_position_embeddings": cfg.max_position_embeddings,
            }
        )
    return cfg


def deepseek_v32_config(config):
    config = {"index_n_heads": 64, "index_head_dim": 128, "index_topk": 2048, **config}
    for name in ("index_topk", "index_head_dim", "index_n_heads"):
        _positive_int(config[name], name)
    if config.get("q_lora_rank", 1536) is None or config["index_head_dim"] < config.get("qk_rope_head_dim", 64):
        raise ValueError(
            "DeepSeek DSA requires latent queries and an index head at least as wide as the rotary slice"
        )
    return config


def axk1_config(config):
    settings = {"n_routed_experts": 192, "first_k_dense_replace": 1, **config}
    schedule = settings.get("mlp_layer_types")
    if schedule is not None and (
        len(schedule) != settings["layers_hidden"] or any(kind not in ("sparse", "dense") for kind in schedule)
    ):
        raise ValueError("AXK1 mlp_layer_types must declare a dense or sparse MLP for every layer")
    return settings


def sarvam_mla_config(config):
    if config.get("model_type") != "sarvam_mla" or config.get("architectures") not in (
        None, [], ["SarvamMLAForCausalLM"], ["DeepseekV3ForCausalLM"]
    ):
        raise ValueError("Expected a SarvamMLAForCausalLM checkpoint")
    if (
        config.get("mtp_layers") or config.get("nextn_predict_layers")
        or not config.get("moe_router_enable_expert_bias", True)
    ):
        raise ValueError("Sarvam MLA requires a bias-corrected expert router and no MTP layers")
    settings = {
        "vocab": 262144, "hidden_size": 4096, "intermediate_size": 16384,
        "layers_hidden": 32, "attention_heads": 64, "q_lora_rank": None,
        "n_group": 1, "topk_group": 1, "first_k_dense_replace": 1, **config,
        "model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"],
    }
    for alias, target, default in (("experts", "n_routed_experts", 128),
                                   ("shared_experts", "n_shared_experts", 1)):
        if alias in config and target in config and config[alias] != config[target]:
            raise ValueError(f"Conflicting Sarvam MLA expert settings {alias} and {target}")
        settings[target] = config.get(alias, config.get(target, default))
    # The released config declares use_qk_norm alongside ordinary MLA latent norms, with no per-head gains.
    settings.pop("use_qk_norm", None)
    scaling = config.get("rope_scaling")
    if scaling and scaling.get("type") == "deepseek_yarn":
        settings["rope_scaling"] = {k: v for k, v in scaling.items() if k != "type"}
        settings["rope_scaling"]["rope_type"] = "yarn"
    return settings


def dots1_config(config):
    settings = {
        "n_routed_experts": 128,
        "n_shared_experts": 2,
        "n_group": 1,
        "topk_group": 1,
        "experts_per_token": 6,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": True,
        "moe_intermediate_size": 1408,
        "first_k_dense_replace": 1,
        **config,
    }
    if settings.get("mlp_bias") or settings.get("moe_layer_freq", 1) != 1 or (
        settings.get("scoring_func", "sigmoid") != "sigmoid"
        or settings.get("topk_method", "noaux_tc") != "noaux_tc"
    ):
        raise ValueError("dots.llm1 requires bias-free MLPs and sigmoid routing with expert score correction")
    count = _positive_int(settings.get("layers_hidden"), "layers_hidden")
    dense = settings["first_k_dense_replace"]
    if type(dense) is not int or not 0 <= dense <= count:
        raise ValueError("Invalid dots.llm1 first_k_dense_replace")
    if settings.get("layer_types") is None:
        start = settings.get("max_window_layers", 62)
        if type(start) is not int or start < 0:
            raise ValueError("Invalid dots.llm1 max_window_layers")
        settings["layer_types"] = [
            "sliding_attention" if settings.get("sliding_window") is not None and index >= start else "full_attention"
            for index in range(count)
        ]
    _positive_int(settings["n_routed_experts"], "n_routed_experts")
    _positive_int(settings["n_shared_experts"], "n_shared_experts")
    _positive_int(settings["moe_intermediate_size"], "moe_intermediate_size")
    _validate_groups(settings)
    return expert_layer_config(settings)


def flint_config(config):
    settings = {
        "vocab": 150144, "hidden_size": 2048, "intermediate_size": 6144,
        "layers_hidden": 49, "attention_heads": 32, "key_value_heads": 4,
        "head_dim": 128, "sliding_window": 513, "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 1024, "experts": 256, "experts_per_token": 6,
        "norm_topk_prob": True, "decoder_sparse_step": 1, "tie_word_embeddings": False,
        **config,
    }
    layers = _positive_int(settings["layers_hidden"], "layers_hidden")
    if settings.get("layer_types") is None:
        settings["layer_types"] = [
            "full_attention" if index < 2 or index % 4 == 1 or index == layers - 1 else "sliding_attention"
            for index in range(layers)
        ]
    full = [i for i, kind in enumerate(settings["layer_types"]) if kind == "full_attention"]
    if (
        settings.get("router_score_function", "sigmoid") != "sigmoid"
        or settings.get("softmax_type", "learnable") != "learnable"
        or settings.get("no_rope_layer_indices", full) != full
        or settings.get("use_sliding_window", True) is not True
    ):
        raise ValueError("Unsupported Flint routing, RoPE or attention sink configuration")
    dense = settings.get("mlp_only_layers")
    if dense is None:
        dense = list(range(min(2, layers)))
    if not isinstance(dense, (list, tuple)) or any(type(index) is not int or not 0 <= index < layers for index in dense):
        raise ValueError("Flint mlp_only_layers must contain valid layer indices")
    count = _positive_int(settings["experts"], "experts")
    if _positive_int(settings["experts_per_token"], "experts_per_token") > count:
        raise ValueError("Flint num_experts_per_tok exceeds num_experts")
    step = _positive_int(settings["decoder_sparse_step"], "decoder_sparse_step")
    shared = settings["shared_expert_intermediate_size"]
    if type(shared) is not int or shared < 0 or type(settings["norm_topk_prob"]) is not bool:
        raise ValueError("Invalid Flint shared expert width or router normalization")
    settings.update(
        n_routed_experts=count,
        mlp_layer_types=["dense" if i in dense or (i + 1) % step else "sparse" for i in range(layers)],
    )
    return expert_layer_config(settings)


def longcat_flash_config(config):
    settings = {
        "router_bias": False, "mla_scale_q_lora": True, "mla_scale_kv_lora": True,
        "layers_hidden": 56, "ffn_hidden_size": 12288, "expert_ffn_hidden_size": 2048,
        "n_routed_experts": 512, "zero_expert_num": 256, "moe_topk": 12, "routed_scaling_factor": 6.0,
        "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_rope_head_dim": 64, "qk_nope_head_dim": 128,
        "v_head_dim": 128, "rms_norm_eps": 1e-5, "rope_theta": 1e7, **config,
    }
    if settings.get("attention_method", "MLA") != "MLA" or settings.get("sliding_window") is not None:
        raise ValueError("LongCat Flash requires full causal MLA")
    if settings.get("zero_expert_type", "identity") != "identity":
        raise ValueError("LongCat Flash requires identity skip experts")
    if settings.get("architectures") == ["LongcatCausalLM"]:
        settings["architectures"] = ["LongcatFlashForCausalLM"]
    if _positive_int(settings["layers_hidden"], "layers_hidden") % 2:
        raise ValueError("LongCat Flash requires paired hidden layers")
    settings["head_dim"] = settings["qk_rope_head_dim"]
    settings["intermediate_size"] = settings["ffn_hidden_size"]
    settings["moe_intermediate_size"] = _positive_int(settings["expert_ffn_hidden_size"], "expert_ffn_hidden_size")
    routed = _positive_int(settings["n_routed_experts"], "n_routed_experts")
    skip = settings["zero_expert_num"] or 0
    if type(skip) is not int or skip < 0:
        raise ValueError("LongCat Flash zero_expert_num must be a nonnegative integer")
    settings["zero_expert_num"] = skip
    top_k = _positive_int(settings["moe_topk"], "moe_topk")
    if top_k > routed + skip:
        raise ValueError("LongCat Flash moe_topk exceeds its learned and identity routes")
    settings["experts_per_token"] = top_k
    rope = settings.get("rope_parameters") or settings.get("rope_scaling")
    if isinstance(rope, dict) and rope.get("rope_type", rope.get("type")) == "deepseek_yarn":
        settings["rope_parameters"] = {
            key: "yarn" if key in ("rope_type", "type") and value == "deepseek_yarn" else value
            for key, value in rope.items()
        }
    return mla_config(settings)


def axk2_config(config):
    count = _positive_int(config.get("layers_hidden"), "layers_hidden")
    settings = {"rms_norm_eps": 1e-6, "gated_norm_rank": 16, "first_k_dense_replace": 1, **config}
    _positive_int(settings["gated_norm_rank"], "gated_norm_rank")
    if any(settings.get(flag, True) is not True for flag in ("gated_norm", "attention_output_gate", "attn_gate_fused")):
        raise ValueError("A.X-K2 requires gated layer norms and a fused query/output gate")
    if settings.get("scoring_func", "sigmoid") != "sigmoid":
        raise ValueError("A.X-K2 requires sigmoid expert scoring")
    schedule = settings.get("mlp_layer_types")
    if schedule is None:
        frequency = _positive_int(settings.get("moe_layer_freq", 1), "moe_layer_freq")
        first_sparse = settings["first_k_dense_replace"]
        schedule = ["sparse" if i >= first_sparse and i % frequency == 0 else "dense" for i in range(count)]
    if len(schedule) != count or any(kind not in ("dense", "sparse") for kind in schedule):
        raise ValueError("A.X-K2 requires a dense or sparse MLP mode for every layer")
    settings["mlp_layer_types"] = schedule
    if "n_group" in settings and settings["n_group"] is None and settings.get("topk_group") is None:
        settings.update(n_group=1, topk_group=1)
    return settings


def glm4_moe_lite_config(config):
    if config.get("model_type") != "glm4_moe_lite" or config.get("architectures") not in (
        None, [], ["Glm4MoeLiteForCausalLM"]
    ):
        raise ValueError("Expected a Glm4MoeLiteForCausalLM checkpoint")
    settings = {
        "vocab": 154880, "hidden_size": 2048, "intermediate_size": 10240,
        "layers_hidden": 47, "attention_heads": 20, "key_value_heads": 20,
        "moe_intermediate_size": 1536, "n_routed_experts": 64, "experts_per_token": 4,
        "routed_scaling_factor": 1.8, "q_lora_rank": 768, "qk_nope_head_dim": 192,
        "v_head_dim": 256, "rms_norm_eps": 1e-5, "n_group": 1, "topk_group": 1,
        **config, "model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"],
    }
    for alias, field in (("head_dim", "qk_rope_head_dim"), ("local_experts", "n_routed_experts")):
        if alias in config:
            if field in config and config[alias] != config[field]:
                raise ValueError(f"Conflicting GLM-4 MoE Lite settings {alias} and {field}")
            settings[field] = config[alias]
    # Glm4MoeLiteConfig defaults to a dense first block even in older configs.
    settings["first_k_dense_replace"] = 1
    schedule = settings.get("mlp_layer_types")
    if schedule is not None and (not isinstance(schedule, list) or len(schedule) != settings["layers_hidden"]
                                 or any(kind not in ("dense", "sparse") for kind in schedule)):
        raise ValueError("GLM-4 MoE Lite requires an explicit dense/sparse MLP type for every layer")
    return settings


def youtu_config(config):
    if config.get("mtp_layers") or config.get("nextn_predict_layers") or config.get("n_routed_experts"):
        raise ValueError("Youtu requires dense decoder layers without auxiliary prediction blocks")
    count = _positive_int(config.get("layers_hidden"), "layers_hidden")
    _positive_int(config.get("q_lora_rank", 1536), "q_lora_rank")
    return {
        "tie_word_embeddings": True,
        **config,
        "n_routed_experts": None,
        "first_k_dense_replace": count,
    }
