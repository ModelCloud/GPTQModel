# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""EXAONE checkpoint field aliases and per-layer schedules."""

import math

from .dimensions import model_dimensions
from .deepseek_config import _validate_groups
from .model_config import _positive_int
from .qwen_config import qwen_vision_config


def _exaone_attention_types(settings, count):
    if settings["sliding_window"] is None:
        return ["full_attention"] * count
    pattern = settings.get("sliding_window_pattern", 4)
    if type(pattern) is int:
        period = _positive_int(pattern, "sliding_window_pattern")
        return ["sliding_attention" if (i + 1) % period else "full_attention" for i in range(count)]
    if not isinstance(pattern, str) or not pattern or set(pattern) - {"L", "G"}:
        raise ValueError("Invalid EXAONE sliding_window_pattern")
    return [
        "sliding_attention" if pattern[i % len(pattern)] == "L" else "full_attention"
        for i in range(count)
    ]


def exaone_config(config):
    width = config.get("hidden_size", 2048)
    settings = {
        "vocab": 102400,
        "hidden_size": width,
        "num_attention_heads": 32,
        "layers_hidden": config.get("layers_hidden", 32),
        "rms_norm_eps": config.get("rms_norm_eps", config.get("layer_norm_epsilon", 1e-5)),
        "hidden_act": config.get("hidden_act", config.get("activation_function", "silu")),
        "tie_word_embeddings": True,
        **config,
        "intermediate_size": config.get("intermediate_size") or 4 * width,
    }
    # The native Transformers checkpoint writer serializes its Llama-based head name.
    if settings.get("architectures") == ["LlamaForCausalLM"]:
        settings["architectures"] = ["ExaoneForCausalLM"]
    if settings.get("sliding_window") is not None:
        raise ValueError("EXAONE 3 requires full attention")
    return settings


def exaone4_config(config):
    if config.get("model_type") not in ("exaone4", "exaone4_5_text"):
        raise ValueError("Expected an EXAONE 4 text checkpoint")
    if config.get("attention_bias") or config.get("mlp_bias"):
        raise ValueError("EXAONE 4 requires bias-free projections")
    settings = {
        "hidden_size": 4096,
        "vocab": 102400,
        "layers_hidden": 32,
        "intermediate_size": 16384,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "rms_norm_eps": 1e-5,
        "sliding_window": 4096,
        **config,
        "model_type": "exaone4",
    }
    if settings.get("layer_types") is None:
        count = _positive_int(settings["layers_hidden"], "layers_hidden")
        settings["layer_types"] = _exaone_attention_types(settings, count)
    return settings


def exaone_moe_config(config):
    settings = {
        "rms_norm_eps": 1e-5,
        "sliding_window": 4096,
        "moe_intermediate_size": 1024,
        "num_experts_per_tok": 8,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        **config,
        "n_routed_experts": config.get("n_routed_experts", config.get("num_experts", 64)),
        "n_shared_experts": config.get("n_shared_experts", config.get("num_shared_experts", 1)),
    }
    if any(settings.get(key) for key in ("attention_bias", "mlp_bias")):
        raise ValueError("K-EXAONE requires bias-free projections")
    if settings.get("scoring_func", "sigmoid") != "sigmoid" or settings.get("topk_method", "noaux_tc") != "noaux_tc":
        raise ValueError("K-EXAONE requires sigmoid routing with expert score correction")
    count = _positive_int(settings.get("layers_hidden"), "layers_hidden")
    windows = settings.get("sliding_windows")
    if windows is not None:
        if not isinstance(windows, list) or len(windows) != count or any(
            type(window) is not int or window < 0 for window in windows
        ):
            raise ValueError("K-EXAONE requires one nonnegative sliding window per layer")
        kinds = ["sliding_attention" if window else "full_attention" for window in windows]
        if settings.get("layer_types") not in (None, kinds):
            raise ValueError("K-EXAONE layer_types must agree with sliding_windows")
        settings["layer_types"] = kinds
        settings["sliding_window"] = max(windows) or None
    if settings.get("layer_types") is None:
        settings["layer_types"] = _exaone_attention_types(settings, count)
    limits = settings.get("swiglu_limits")
    if limits is None:
        limits = [settings.get("swiglu_limit") or 0] * count
    if not isinstance(limits, list) or len(limits) != count or any(
        type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0 for limit in limits
    ):
        raise ValueError("K-EXAONE requires one nonnegative SwiGLU limit per layer")
    settings["swiglu_limits"] = limits
    if settings.get("mlp_layer_types") is None:
        prefix = settings.get("first_k_dense_replace", 1)
        if type(prefix) is not int or not 0 <= prefix <= count:
            raise ValueError("Invalid K-EXAONE first_k_dense_replace")
        settings["mlp_layer_types"] = ["dense"] * prefix + ["sparse"] * (count - prefix)
    mlp_types = settings["mlp_layer_types"]
    if not isinstance(mlp_types, list) or len(mlp_types) != count or any(
        kind not in ("dense", "sparse") for kind in mlp_types
    ):
        raise ValueError("K-EXAONE requires a dense or sparse MLP for each layer")
    _positive_int(settings["n_shared_experts"], "num_shared_experts")
    _positive_int(settings["moe_intermediate_size"], "moe_intermediate_size")
    _validate_groups(settings)
    return settings


def exaone45_config(config):
    config = model_dimensions(config)
    architecture = "Exaone4_5_ForConditionalGeneration"
    if config.get("model_type") != "exaone4_5" or config.get("architectures") not in (None, [], [architecture]):
        raise ValueError(f"Expected an {architecture} checkpoint")
    text = config.get("text_config") or {}
    vision = qwen_vision_config(config.get("vision_config") or {}, num_key_value_heads=8)
    if text.get("model_type") not in (None, "exaone4", "exaone4_5_text") or vision.get("model_type") not in (
        None, "exaone4_5_vision",
    ):
        raise ValueError("Unexpected EXAONE 4.5 text or vision architecture")
    tied = bool(config.get("tie_word_embeddings", False))
    text = {
        "hidden_size": 4096, **text, "model_type": "exaone4",
        "tie_word_embeddings": tied, "quantization_config": config.get("quantization_config"),
    }
    if vision["out_hidden_size"] != text["hidden_size"]:
        raise ValueError("EXAONE 4.5 merged patch width must match the decoder width")
    return {
        "image_token_id": 67, "video_token_id": 68, **config,
        "tie_word_embeddings": tied, "text_config": text, "vision_config": vision,
    }
