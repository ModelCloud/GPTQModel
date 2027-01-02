# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint field normalization for standalone model construction."""


import math
from dataclasses import dataclass

from .dimensions import embedding_rows, model_dimensions
from .mla_config import LatentProjectionConfig


def normalize_iquest_q1_router_dtype(value) -> str:
    import torch

    if isinstance(value, torch.dtype):
        name = str(value).removeprefix("torch.")
    elif isinstance(value, str):
        name = value.strip().lower().removeprefix("torch.")
    else:
        raise ValueError(f"`moe_router_dtype` must name a floating torch dtype, got {value!r}")

    aliases = {
        "fp32": "float32",
        "float32": "float32",
        "fp16": "float16",
        "float16": "float16",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
    }
    normalized = aliases.get(name)
    if normalized is None:
        raise ValueError(f"`moe_router_dtype` must be fp32, fp16, or bf16, got {value!r}")

    return normalized


def rotary_parameters(config):
    """Resolve families where empty current parameters fall back to legacy scaling."""
    return config.get("rope_parameters") or config.get("rope_scaling") or {}


def telechat_config(config):
    config = model_dimensions(config)
    if config.get("model_type") != "telechat" or config.get("architectures") not in (
        None, [], ["TelechatForCausalLM"], ["Telechat2ForCausalLM"], ["TeleChat2ForCausalLM"],
    ):
        raise ValueError("Expected a TeleChat causal language model")
    policy = config.get("telechat_rope_policy") or ("modern" if "rope_theta" in config else "legacy")
    precision = config.get("telechat_rope_precision") or (
        str(config.get("dtype", config.get("torch_dtype", "float16"))).removeprefix("torch.")
        if policy == "modern" else "float16"
    )
    heads = config.get("attn_heads")
    cfg = {
        "layer_norm_epsilon": 1e-5,
        "training_seqlen": 8192,
        "base_seqlen": 4096,
        "rope_theta": 10000.0,
        "apply_residual_connection_post_layernorm": False,
        "embed_layernorm": False,
        **config,
        "layers_hidden": config.get("layers_hidden"),
        "attn_heads": heads,
        "kv_heads": config.get("kv_heads") or heads,
        "hidden_size": config.get("n_embed", config.get("hidden_size")),
        "telechat_rope_policy": policy,
        "telechat_rope_precision": precision,
    }
    _positive_int(cfg["layers_hidden"], "n_layer")
    heads = _positive_int(cfg["attn_heads"], "n_head")
    width = _positive_int(cfg["hidden_size"], "hidden_size")
    _positive_int(cfg.get("vocab"), "vocab")
    kv_heads = _positive_int(cfg["kv_heads"], "kv_heads")
    head_dim = width // heads
    if heads % kv_heads or width % heads or head_dim <= 2 or head_dim % 2:
        raise ValueError("Invalid TeleChat grouped attention geometry")
    for name in ("training_seqlen", "base_seqlen", "ffn_hidden_size"):
        _positive_int(cfg[name], name)
    _positive_float(cfg["rope_theta"], "rope_theta")
    _positive_float(cfg["layer_norm_epsilon"], "layer_norm_epsilon")
    if cfg["telechat_rope_policy"] not in ("modern", "legacy"):
        raise ValueError("Invalid TeleChat rotary policy")
    cfg.pop("n_embed", None)
    cfg["head_dim"] = head_dim
    return cfg


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def attn_head_dim(value, hidden, heads):
    if value is None and hidden % heads:
        raise ValueError("hidden_size must be divisible by num_attention_heads without an explicit head_dim")
    return _positive_int(hidden // heads if value is None else value, "head_dim")


def _positive_float(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


@dataclass(frozen=True)
class LongRoPEConfig:
    theta: float
    original_length: int
    scale: float
    factors: tuple[tuple[float, ...], tuple[float, ...]]

    @classmethod
    def from_parameters(cls, parameters, width, theta, original_length, scale):
        factors = tuple(frequency_factors(parameters, name, width) for name in ("short_factor", "long_factor"))
        return cls(theta, original_length, _positive_float(scale, "attention_factor"), factors)


def frequency_factors(params, name, head_dim):
    factors = params.get(name)
    if not isinstance(factors, (tuple, list)) or len(factors) != head_dim // 2:
        raise ValueError(f"{name} requires one value per rotary frequency")
    return tuple(_positive_float(value, name) for value in factors)


def _rope_config(config):
    scaling = config.get("rope_parameters")
    if scaling is None:
        scaling = config.get("rope_scaling")
    if scaling is None:
        scaling = {}
    if not isinstance(scaling, dict):
        raise ValueError("Expected a single Llama rotary configuration")
    kind = scaling.get("rope_type", scaling.get("type", "default"))
    if "type" in scaling and scaling["type"] != kind:
        raise ValueError("Conflicting rotary type declarations")
    if config["model_type"] == "iquestloopcoder" and kind != "default":
        raise ValueError("iquestloopcoder requires default rotary embeddings")
    linear = kind == "linear" and config["model_type"] in ("instella", "klear")
    if config["model_type"] == "instella" and kind != "default" and not linear:
        raise ValueError(f"Unsupported Instella rotary type {kind!r}")
    mla = config["model_type"] in (
        "axk1", "axk2", "deepseek_v2", "deepseek_v3", "deepseek_v32", "glm_moe_dsa", "kimi_k2", "longcat_flash", "xing4_0",
    )
    scaled_rotary = config["model_type"] in (
        "dream", "llama", "internlm2", "deci", "nemotron-nas", "mobilellm", "nanbeige",
        "hunyuan_v1_dense", "hunyuan_v1_moe", "brumby",
    ) and kind in ("linear", "dynamic")
    longrope = kind == "longrope" and config["model_type"] == "llama"
    ministral = config["model_type"] in ("ministral3", "nemotron_labs_diffusion", "nemotron_labs_diffusion_vlm")
    if kind not in ("default", "llama3") and not (scaled_rotary or linear or longrope) and not (
        kind == "yarn" and (mla or ministral or config["model_type"] in (
            "dream", "qwen2", "qwen3", "qwen3_moe", "mellum", "olmo3", "exaone", "exaone4", "solar_open",
            "laguna", "gpt_oss", "k2_horizon", "klear", "brumby", "qwen3_5_text", "qwen3_5_moe_text",
        ))
    ):
        raise ValueError(f"Unsupported rotary type {kind!r}")
    fields = {"type", "rope_type", "rope_theta", "partial_rotary_factor"}
    if scaled_rotary or linear:
        fields.add("factor")
    if kind == "llama3":
        fields.update(("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"))
    if longrope:
        fields.update(("factor", "original_max_position_embeddings", "attention_factor", "short_factor", "long_factor"))
    if kind == "yarn":
        fields.update(
            ("factor", "original_max_position_embeddings", "attention_factor", "beta_fast", "beta_slow", "truncate")
        )
    if kind == "yarn" and (mla or ministral):
        fields.update(("mscale", "mscale_all_dim"))
    if scaling.keys() - fields:
        raise ValueError(f"Unsupported rotary fields {sorted(scaling.keys() - fields)}")
    if (
        config["model_type"] not in (
            "nemotron", "stablelm", "glm", "glm4", "glm4_moe", "bamba", "minimax", "minimax_m2", "laguna", "bailing_moe",
            "minimax_m3_vl_text", "solar_open2", "bailing_hybrid", "recurrent_gemma", "mimo_v2", "mimo_v2_flash", "zaya",
            "spark2_5", "llada2_moe", "iquest_q1",
        )
        and scaling.get("partial_rotary_factor", config.get("partial_rotary_factor", 1.0)) != 1
    ):
        raise ValueError("Llama requires full-head rotary embeddings")
    default_theta = (
        None if config["model_type"] == "olmo_hybrid"
        else 500000 if config["model_type"] == "iquestloopcoder"
        else 10000
    )
    theta = scaling.get("rope_theta", config.get("rope_theta", default_theta))
    if config["model_type"] == "olmo_hybrid" and kind == "default" and theta is None:
        return None
    rope = {"type": kind, "theta": _positive_float(theta, "rope_theta")}
    if scaled_rotary:
        rope["factor"] = _positive_float(scaling.get("factor", 1.0), "factor")
        if rope["factor"] < 1:
            raise ValueError("Rotary scaling factor must be at least one")
    if linear:
        rope["factor"] = _positive_float(scaling.get("factor"), "factor")
        if rope["factor"] <= 1:
            raise ValueError(f"{config['model_type'].capitalize()} linear RoPE requires factor > 1")
    if kind == "llama3":
        for name in ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"):
            rope[name] = _positive_float(scaling.get(name), name)
        low = rope["low_freq_factor"]
        high = rope["high_freq_factor"]
        if rope["factor"] < 1 or high < low or (high == low and config.get("model_type") != "llama4_text"):
            raise ValueError("Invalid Llama 3 rotary scaling factors")
    if longrope:
        maximum = _positive_int(config.get("max_position_embeddings", 2048), "max_position_embeddings")
        original = _positive_int(scaling.get("original_max_position_embeddings", maximum),
                                 "original_max_position_embeddings")
        factor = _positive_float(scaling.get("factor", maximum / original), "factor")
        scale = scaling.get("attention_factor")
        if original < 2:
            raise ValueError("LongRoPE requires at least two original positions")
        if scale is None:
            scale = math.sqrt(1 + math.log(max(1, factor)) / math.log(original))
        width = attn_head_dim(config.get("head_dim"), config["hidden_size"], config["attn_heads"])
        rope["longrope"] = LongRoPEConfig.from_parameters(scaling, width, rope["theta"], original, scale)
    if kind == "yarn":
        maximum = config.get("max_position_embeddings", 32768)
        original = _positive_int(
            scaling.get("original_max_position_embeddings", maximum), "original_max_position_embeddings"
        )
        factor = scaling.get("factor")
        if factor is None:
            factor = _positive_int(maximum, "max_position_embeddings") / original
        factor = _positive_float(factor, "factor")
        amplitude = scaling.get("attention_factor")
        if amplitude is None:
            correction = 0.1 * math.log(max(factor, 1.0))
            mscale, mscale_all = scaling.get("mscale"), scaling.get("mscale_all_dim")
            if mscale is not None and mscale_all is not None and not (mla and (mscale == 0 or mscale_all == 0)):
                numerator = 1 + correction * _positive_float(mscale, "mscale")
                denominator = 1 + correction * _positive_float(mscale_all, "mscale_all_dim")
                amplitude = numerator / denominator
            else:
                amplitude = 1 + correction
        rope.update(
            factor=factor,
            original=original,
            attention_factor=_positive_float(amplitude, "attention_factor"),
            beta_fast=_positive_float(scaling.get("beta_fast", 32), "beta_fast"),
            beta_slow=_positive_float(scaling.get("beta_slow", 1), "beta_slow"),
            truncate=scaling.get("truncate", True),
        )
        if (
            (factor < 1 and config["model_type"] != "nemotron_labs_diffusion")
            or rope["theta"] <= 1
            or rope["beta_fast"] < rope["beta_slow"]
            or (not mla and rope["beta_fast"] == rope["beta_slow"])
            or type(rope["truncate"]) is not bool
        ):
            raise ValueError("Invalid YaRN scaling parameters")
    return rope


def _configured_sliding_windows(config, title, *, allow_unbounded=False):
    count = config["layers_hidden"]
    enabled = config.get("use_sliding_window", False)
    if type(enabled) is not bool:
        raise ValueError("use_sliding_window must be a boolean")
    window = config.get("sliding_window", 4096) if enabled else None
    if window is not None:
        _positive_int(window, "sliding_window")
    types = config.get("layer_types")
    if types is None:
        start = config.get("max_window_layers", 28)
        if type(start) is not int or start < 0:
            raise ValueError("max_window_layers must be a nonnegative integer")
        return tuple(window if i >= start else None for i in range(count))
    return _explicit_layer_windows(types, count, window, title, allow_unbounded=allow_unbounded)


def _explicit_layer_windows(types, count, window, title, *, allow_unbounded=False):
    if not isinstance(types, list) or len(types) != count or any(
        kind not in ("full_attention", "sliding_attention") for kind in types
    ):
        raise ValueError(f"layer_types must declare full or sliding attention for each {title} layer")
    if "sliding_attention" in types and window is None and not allow_unbounded:
        raise ValueError(f"{title} sliding layers require an enabled, positive sliding_window")
    return tuple(window if kind == "sliding_attention" else None for kind in types)


def normalize_decoder_config(config, family, *, dense_projections=False):
    checkpoint_family = family
    if family == "marin":
        family = "qwen3"
    title = {
        "apertus1p5_text": "Apertus1p5Text",
        "aria_text": "AriaText",
        "minicpm": "MiniCPM",
        "minicpm3": "MiniCPM3",
        "iquestloopcoder": "IQuestLoopCoder",
        "iquest_q1": "IQuestQ1",
        "minicpm5_moe": "MiniCPM5MoE",
        "ernie4_5": "Ernie4_5",
        "ernie4_5_moe": "Ernie4_5_Moe",
        "hunyuan_v1_dense": "HunYuanDenseV1",
        "hunyuan_v1_moe": "HunYuanMoEV1",
        "exaone_moe": "ExaoneMoe",
        "mobilellm": "MobileLLM",
        "bitnet": "BitNet",
        "diffllama": "DiffLlama",
        "nemotron_h": "NemotronH",
        "nemotron_labs_diffusion": "NemotronLabsDiffusion",
        "nemotron_labs_diffusion_vlm": "NemotronLabsDiffusionVLM",
        "nemotron_h_puzzle": "NemotronHPuzzle",
        "falcon_h1": "FalconH1",
        "flex_olmo": "FlexOlmo",
        "olmo_hybrid": "OlmoHybrid",
        "gpt_oss": "GptOss",
        "k2_horizon": "K2Horizon",
        "lara_mini": "LaraMini",
        "grinmoe": "GRINMoE",
        "nanochat": "NanoChat",
        "internlm": "InternLM",
        "internlm2": "InternLM2",
        "lfm2_moe": "Lfm2Moe",
        "deci": "DeciLM",
        "nemotron-nas": "DeciLM",
        "llama4_text": "Llama4",
        "longllama": "LongLlama",
        "mllama_text_model": "Mllama",
        "axk1": "AXK1",
        "axk2": "AXK2",
        "deepseek_v2": "DeepseekV2",
        "glm4_moe": "Glm4Moe",
        "glm_moe_dsa": "GlmMoeDsa",
        "hy_v3": "HYV3",
        "inkling_text": "Inkling",
        "hy_v4": "HYV4",
        "kolibri1": "Kolibri1",
        "kolibri1_1": "Kolibri1_1",
        "solar_open": "SolarOpen",
        "deepseek_v3": "DeepseekV3",
        "deepseek_v32": "DeepseekV32",
        "dots3_note_text": "Dots3Note",
        "xing4_0": "Xing4_0",
        "kimi_k2": "DeepseekV3",
        "longcat_flash": "LongcatFlash",
        "mimo": "MiMo",
        "mimo_v2": "MiMoV2",
        "mimo_v2_flash": "MiMoV2Flash",
        "muse_glimmer_text": "MuseGlimmerText",
        "qwen2_moe": "Qwen2Moe",
        "qwen3_moe": "Qwen3Moe",
        "klear": "KlearMoe",
        "cohere2_moe": "Cohere2Moe",
        "hyperclovax": "HyperCLOVAX",
        "hrm_text": "HrmText",
        "inkling2_text": "Inkling2",
        "inkling2_loop_text": "Inkling2Loop",
        "stablelm": "StableLm",
        "seed_oss": "SeedOss",
        "solar_open2": "SolarOpen2",
        "kimi_linear": "KimiLinear",
        "recurrent_gemma": "RecurrentGemma",
        "raon1_mini": "Raon1Mini",
        "cohere_compass_text": "CohereCompass",
        "granite_swa": "GraniteSWA",
        "granitemoe": "GraniteMoe",
        "granitemoe_swa": "GraniteMoeSWA",
        "granitemoehybrid": "GraniteMoeHybrid",
        "granitemoeshared": "GraniteMoeShared",
        "jetmoe": "JetMoE",
        "minimax": "MiniMax",
        "minimax_m2": "MiniMaxM2",
        "minimax_m3_vl_text": "MiniMaxM3VL",
        "spark2_5": "Spark2_5",
    }.get(family, family.capitalize())
    mixed_schedule = family in ("afmoe", "exaone_moe", "ergo", "iquest_q1") or family in (
        "cohere2", "cohere2_moe", "cohere_compass_text", "cwm", "granite_swa", "granitemoe_swa", "mellum",
        "dots1", "laguna", "gpt_oss", "dory", "flint", "mimo_v2", "mimo_v2_flash", "beam", "hy_v3", "ricursive",
        "spark2_5", "ouro", "olmo3", "inkling2_text", "inkling2_loop_text", "muse_glimmer_text",
    )
    uses_qwen_windows = family in ("brumby", "mimo", "qwen2", "qwen2_moe", "qwen3", "iquest_q1")
    if not isinstance(config, dict) or config.get("model_type") != checkpoint_family:
        raise ValueError(f"Standalone{title} requires model_type='{checkpoint_family}'")
    architecture = {
        "dream": "DreamModel",
        "nemotron_labs_diffusion": "NemotronLabsDiffusionModel",
        "nemotron_labs_diffusion_vlm": "NemotronLabsDiffusionVLMModel",
    }.get(family, title + "ForCausalLM")
    if config.get("architectures") and config["architectures"] != [architecture]:
        raise ValueError(f"Standalone{title} requires a {architecture} checkpoint")
    if family not in (
        "aria_text", "bitnet", "zamba", "zamba2", "starcoder2", "ministral3", "nemotron_labs_diffusion",
        "nemotron_labs_diffusion_vlm", "phimoe", "jais2", "nanochat", "arcee", "nemotron",
        "apertus", "apertus1p5_text", "minicpm", "minicpm3", "hunyuan_v1_dense", "hunyuan_v1_moe", "minimax_m3_vl_text",
        "recurrent_gemma", "ergo", "spark2_5", "inkling_text", "raon1_mini",
    ) and config.get("hidden_act", "silu") != "silu":
        raise ValueError(f"Standalone{title} requires SiLU")
    window = config.get("sliding_window", 4096 if family == "mistral" else None)
    if family in (
        "llama", "jais2", "glm", "glm4", "helium", "seed_oss", "stablelm", "apertus", "apertus1p5_text",
        "minicpm", "minicpm3", "mobilellm", "nanbeige", "ernie4_5", "ernie4_5_moe",
    ) and window is not None:
        raise ValueError(f"Standalone{title} requires full causal attention")
    if not uses_qwen_windows and window is not None:
        _positive_int(window, "sliding_window")
    if family in ("mimo", "qwen2", "qwen3") and any(
        config.get(key) for key in ("mlp_bias", "experts", "local_experts", "vision_config")
    ):
        raise ValueError(f"Standalone{title} requires the dense text decoder")
    if family in ("mistral", "ministral3") and any(
        config.get(k)
        for k in (
            "attention_bias",
            "mlp_bias",
            "use_qkv_bias",
            "local_experts",
            "experts",
            "interleaved_sliding_window",
        )
    ):
        raise ValueError(f"Standalone{title} requires the standard bias-free dense decoder")
    if family == "iquestloopcoder" and (
        config.get("attention_bias") or config.get("mlp_bias") or config.get("tie_word_embeddings")
        or config.get("sliding_window") is not None
    ):
        raise ValueError(f"Standalone{title} requires bias-free untied projections and looped local attention")
    if (
        config.get("is_encoder_decoder")
        or config.get("rope_interleaved")
        or config.get("add_cross_attention")
        or (
            config.get("use_qk_norm")
            and family not in (
                "bailing_moe", "bailing_hybrid", "glm4_moe", "llama4_text", "qwen3", "qwen3_moe", "mellum", "cohere", "cohere2",
                "cohere2_moe", "cohere_compass_text", "hunyuan_v1_dense", "hunyuan_v1_moe", "minimax_m2",
                "minimax_m3_vl_text", "solar_open2", "klear", "llada2_moe",
            )
        )
        or config.get("attention_logit_softcapping")
        or (
            family not in ("beam", "nanochat", "inkling2_text", "inkling2_loop_text", "muse_glimmer_text")
            and config.get("final_logit_softcapping")
        )
    ):
        raise ValueError(f"Unsupported {title} decoder configuration")
    if config.get("pretraining_tp", 1) != 1:
        raise ValueError(f"Standalone{title} requires pretraining_tp=1")
    _positive_int(embedding_rows(config), "vocab")
    for name in ("hidden_size", "intermediate_size", "layers_hidden", "attn_heads"):
        _positive_int(config.get(name), name)
    for name in ("attention_bias", "mlp_bias", "tie_word_embeddings"):
        if name in config and type(config[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    hidden, heads = config["hidden_size"], config["attn_heads"]
    default_kv = {"mimo": 32, "mistral": 8, "qwen2": 32, "qwen3": 32}.get(family, heads)
    configured_kv = config.get("kv_heads", default_kv)
    kv_heads = _positive_int(heads if configured_kv is None else configured_kv, "kv_heads")
    if heads % kv_heads:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    head_dim = config.get("head_dim", 128 if family == "qwen3" else None)
    head_dim = attn_head_dim(head_dim, hidden, heads)
    if head_dim % 2:
        raise ValueError("head_dim must be even for rotary embeddings")
    if family == "iquestloopcoder":
        _positive_int(config.get("loop_num", 2), "loop_num")
        window_tokens = _positive_int(config.get("loop_window_size", 64), "loop_window_size")
        if heads * head_dim != hidden:
            raise ValueError("iquestloopcoder requires head_dim * attn_heads == hidden_size")
        if _positive_int(config.get("max_position_embeddings", 8192), "max_position_embeddings") < window_tokens:
            raise ValueError("max_position_embeddings must be at least loop_window_size")
    uniform_attention = "sliding_attention" if window else "full_attention"
    if family in ("axk2", "deepseek_v32", "glm_moe_dsa"):
        uniform_attention = "indexed_attention"
    if (
        not uses_qwen_windows
        and not mixed_schedule
        and family not in (
            "lfm2", "lfm2_moe", "lfm3", "minimax", "minimax_m3_vl_text", "solar_open2", "kimi_linear", "olmo_hybrid", "zaya",
            "dots3_note_text", "inkling_text", "kolibri1", "kolibri1_1", "lara_mini", "glm5_next_text",
        )
        and config.get("layer_types") is not None
        and config["layer_types"]
        != [uniform_attention] * config["layers_hidden"]
    ):
        raise ValueError(f"Standalone{title} requires a uniform attention schedule matching sliding_window")
    if family != "cohere2_moe" or config.get("rms_norm_eps") is not None:
        _positive_float(config.get("rms_norm_eps", 1e-6), "rms_norm_eps")
    group = None if dense_projections else packed_group_size(config)
    if uses_qwen_windows:
        windows = _configured_sliding_windows(config, title, allow_unbounded=family == "brumby")
    elif family == "exaone_moe" and config.get("sliding_windows") is not None:
        windows = tuple(window or None for window in config["sliding_windows"])
    elif family in ("lfm3", "zaya", "dots3_note_text", "inkling_text", "kolibri1", "kolibri1_1", "lara_mini"):
        windows = tuple(
            window if kind in ("sliding_attention", "hybrid_sliding") else None for kind in config["layer_types"]
        )
    elif mixed_schedule:
        windows = _explicit_layer_windows(
            config["layer_types"], config["layers_hidden"], window, title, allow_unbounded=family == "ricursive",
        )
    else:
        windows = (window,) * config["layers_hidden"]
    if family == "iquest_q1":
        parameters = config["rope_parameters"]
        if not isinstance(parameters, dict) or not set(config["layer_types"]).issubset(parameters):
            raise ValueError("IQuestQ1 requires rotary parameters for each attention type")
        rope = {}
        for window, kind in zip(windows, config["layer_types"], strict=True):
            if window in rope:
                continue
            spec = parameters[kind]
            value = _rope_config(dict(config, rope_parameters=spec))
            value["partial_rotary_factor"] = float(spec["partial_rotary_factor"])
            rope[window] = value
    elif family in ("mellum", "dory", "beam", "spark2_5", "olmo3"):
        parameters = config["rope_parameters"]
        if not isinstance(parameters, dict) or (family != "beam" and not set(config["layer_types"]).issubset(parameters)):
            raise ValueError(f"{title} requires rotary parameters for each attention type")
        rope = {
            window: None if family == "beam" and parameters.get(kind) is None
            else _rope_config(dict(config, rope_parameters=parameters[kind]))
            for window, kind in dict(zip(windows, config["layer_types"], strict=True)).items()
        }
    else:
        rope = _rope_config(config)
    return heads, kv_heads, head_dim, group, rope, windows


def packed_group_size(config):
    """Validate the checkpoint quantization metadata and return its group size."""
    quant = config.get("quantization_config")
    if isinstance(quant, dict) and str(quant.get("quant_method") or quant.get("method")).lower() == "gptq":
        from .gptq import validate_gptq_config

        return validate_gptq_config(quant)
    if (
        not isinstance(quant, dict)
        or type(quant.get("bits")) is not int
        or quant["bits"] != 4
        or quant.get("sym", False)
        or quant.get("zero_point", True) is not True
    ):
        raise ValueError("Expected asymmetric 4-bit AWQ with zero points or a supported GPTQ configuration")
    if not (quant.get("quant_method") or quant.get("method")):
        raise ValueError("The checkpoint must declare the AWQ quantization method")
    for name, expected in (
        ("quant_method", "awq"),
        ("method", "awq"),
        ("version", "gemm"),
        ("format", "gemm"),
        ("checkpoint_format", "gemm"),
    ):
        if name in quant and str(quant[name]).lower() != expected:
            raise ValueError(f"Unsupported AWQ {name}={quant[name]!r}")
    group = quant.get("group_size")
    if type(group) is not int or (group <= 0 and group != -1):
        raise ValueError("AWQ group_size must be positive or -1")
    return group


def xverse_config(config):
    count = config.get("experts", 0)
    if type(count) is not int or count < 0:
        raise ValueError("num_experts must be a nonnegative integer")
    top_k = config.get("moe_top_k", 6)
    if count and _positive_int(top_k, "moe_top_k") > count:
        raise ValueError("moe_top_k exceeds num_experts")
    shared = config.get("shared_experts")
    if shared is not None:
        _positive_int(shared, "shared_experts")
        if not count:
            raise ValueError("Shared XVERSE experts require routed experts")
    if config.get("sliding_window") is not None or config.get("mlp_bias"):
        raise ValueError("XVERSE requires full attention and bias-free feedforward projections")

    original_length = _positive_int(config.get("max_position_embeddings", 8192), "max_position_embeddings")
    policy = config.get("xverse_rope_type")
    if policy is None:
        old_256k = not count and original_length == 32768 and config.get("max_tokenizer_truncation") == 262144
        policy = "dynamic_256k" if old_256k else "default"
    if policy not in ("default", "dynamic_256k") or (count and policy == "dynamic_256k"):
        raise ValueError("Unsupported XVERSE rotary policy")
    dynamic = policy == "dynamic_256k"
    rope = config.get("rope_parameters")
    if rope is None:
        rope = config.get("rope_scaling")
    if rope is None:
        rope = {}
    if not isinstance(rope, dict) or rope.keys() - {"rope_type", "type", "rope_theta", "factor"}:
        raise ValueError("Unsupported XVERSE rotary parameters")
    kind = rope.get("rope_type", rope.get("type", "default"))
    if rope.get("type", kind) != kind or kind not in ("default", "linear") or (kind == "linear" and not count):
        raise ValueError("XVERSE standalone supports default rotary and linear scaling for MoE")
    factor = 1.0
    if kind == "linear":
        factor = _positive_float(rope.get("factor"), "factor")
        if factor <= 1:
            raise ValueError("XVERSE linear scaling requires factor > 1")
    default_theta = 500000.0 if dynamic else 10000.0
    legacy_theta = config.get("rope_theta")
    theta = rope.get("rope_theta", default_theta if legacy_theta is None else legacy_theta)
    persistent = config.get("xverse_rope_persistent")
    if persistent is None:
        persistent = not count
    if type(persistent) is not bool:
        raise ValueError("xverse_rope_persistent must be a boolean")
    packed = {**config, "xverse_rope_persistent": persistent}
    settings = {
        **packed, "shared_experts": shared, "local_experts": count, "experts_per_token": top_k,
        "rope_parameters": {"rope_type": "default", "rope_theta": theta},
    }
    if count and config.get("architectures") == ["XverseMoeForCausalLM"]:
        settings["architectures"] = ["XverseForCausalLM"]
    return packed, settings, original_length, dynamic, factor

def mla_config(config):
    """Resolve projection defaults and the YaRN attention scale once for all MLA layers."""
    rope = rotary_parameters(config)
    if not isinstance(rope, dict):
        raise ValueError("Expected a rotary parameter dictionary")
    config = config.copy()
    LatentProjectionConfig.translate(config, "latent_projection", checkpoint=False)
    projection = config["latent_projection"]
    scale = (projection.content_dim + projection.rotary_dim) ** -0.5
    if rope.get("rope_type", rope.get("type")) == "yarn" and rope.get("factor", 1) > 1:
        scale *= (1 + 0.1 * rope.get("mscale_all_dim", 0) * math.log(rope["factor"])) ** 2
    return {
        "attention_bias": False,
        "projection_norm_eps": 1e-6,
        "rope_interleave": True,
        **config,
        "mla_attention_scale": scale,
    }


def _partial_rotary_width(config, head_dim, default_factor):
    rope = rotary_parameters(config)
    factor = _positive_float(
        rope.get("partial_rotary_factor", config.get("partial_rotary_factor", default_factor)), "partial_rotary_factor"
    )
    width = int(factor * head_dim)
    if factor > 1 or width < 2 or width % 2:
        raise ValueError("Partial rotary width must be even and between two and head_dim")
    return width
