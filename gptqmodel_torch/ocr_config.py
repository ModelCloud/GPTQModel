# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for OCR decoders."""

from .deepseek_config import _validate_groups, expert_layer_config
from .model_config import _positive_int


def _subconfig(value, model_type):
    if value is None:
        return {}
    if not isinstance(value, dict) or value.get("model_type", model_type) != model_type:
        raise ValueError(f"Expected a {model_type} configuration")
    return value


def _legacy_text(config):
    language = config.get("language_config")
    vision = config.get("vision_config")
    projector = config.get("projector_config")
    if (
        not isinstance(language, dict) or language.get("use_mla") is not False
        or not isinstance(vision, dict) or vision.get("model_name") != "deepencoderv2"
        or vision.get("image_size") != 1024
        or not isinstance(projector, dict) or projector.get("projector_type") != "linear"
        or projector.get("input_dim") != 896 or projector.get("n_embed") != language.get("hidden_size")
        or config.get("use_mla", False) is not False
    ):
        raise ValueError("Unsupported legacy DeepSeek-OCR2 configuration")
    # The publisher repeats several language fields at the root. A conflict
    # would be ambiguous because the original class consumes both layouts.
    if any(key in config and config[key] != value for key, value in language.items() if key not in (
        "architectures", "auto_map", "model_type",
    )):
        raise ValueError("Conflicting legacy DeepSeek-OCR2 text settings")
    return {key: value for key, value in language.items() if key not in ("architectures", "auto_map", "model_type")}


def deepseek_ocr2_text_config(config, legacy):
    source = _legacy_text(config) if legacy else _subconfig(config.get("text_config"), "deepseek_ocr2_text")
    settings = {
        "hidden_size": 1280, "vocab_size": 129280, "intermediate_size": 6848,
        "num_attention_heads": 10, "num_hidden_layers": 12, "num_key_value_heads": 10,
        "rope_theta": 10000.0, "first_k_dense_replace": 1, "moe_intermediate_size": 896,
        "n_routed_experts": 64, "n_shared_experts": 2, "num_experts_per_tok": 6,
        "n_group": 1, "topk_group": 1, "topk_method": "greedy", "routed_scaling_factor": 1.0,
        **source, "model_type": "deepseek_ocr2_text", "norm_topk_prob": False,
        "quantization_config": config.get("quantization_config"),
    }
    if (
        config.get("tie_word_embeddings", False) or source.get("tie_word_embeddings", False)
        or source.get("attention_bias", False) or source.get("mlp_bias", False)
        or source.get("sliding_window") is not None or source.get("norm_topk_prob", False)
        or source.get("use_mla", False) or source.get("scoring_func", "softmax") != "softmax"
        or settings["topk_method"] not in ("greedy", "group_limited_greedy")
    ):
        raise ValueError("Unsupported DeepSeek-OCR2 text attention or routing settings")
    for key in ("n_routed_experts", "moe_intermediate_size", "n_shared_experts"):
        _positive_int(settings[key], f"text_config.{key}")
    _validate_groups(settings, v2=True)
    settings = expert_layer_config(settings)
    schedule = settings["mlp_layer_types"]
    if len(schedule) != settings["num_hidden_layers"] or any(kind not in ("dense", "sparse") for kind in schedule):
        raise ValueError("Invalid DeepSeek-OCR2 MLP layer schedule")
    return settings
