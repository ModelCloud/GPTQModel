# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize GLM checkpoint settings for multimodal and expert decoders."""

from .model_config import _positive_int, rotary_parameters


_GLM4_MOE_DEFAULTS = {
    "vocab_size": 151552, "hidden_size": 4096, "intermediate_size": 10944,
    "num_hidden_layers": 46, "num_attention_heads": 96, "num_key_value_heads": 8,
    "rms_norm_eps": 1e-5, "moe_intermediate_size": 1408, "num_experts_per_tok": 8,
    "n_routed_experts": 128, "n_shared_experts": 1, "routed_scaling_factor": 1.0,
    "n_group": 1, "topk_group": 1, "first_k_dense_replace": 1, "norm_topk_prob": True,
}


_VISION_DEFAULTS = {
    "depth": 24, "num_heads": 12, "hidden_size": 1536, "out_hidden_size": 4096,
    "intermediate_size": 13696, "patch_size": 14, "temporal_patch_size": 2, "spatial_merge_size": 2,
    "in_channels": 3, "hidden_act": "silu", "rms_norm_eps": 1e-5, "image_size": 336,
}


def glm_vision_config(config, family, architecture):
    if config.get("model_type") != family or config.get("architectures") not in (None, [], [architecture]):
        raise ValueError(f"Expected a {architecture} checkpoint")
    text, vision = config.get("text_config"), config.get("vision_config")
    if not isinstance(text, dict) or not isinstance(vision, dict):
        raise ValueError(f"{family} requires text and vision checkpoint configs")
    ocr = family == "glm_ocr"
    moe = family == "glm4v_moe"
    vision_types = (None, family + "_vision") if ocr else (None, family, family + "_vision")
    if text.get("model_type") not in (None, family + "_text") or vision.get("model_type") not in vision_types:
        raise ValueError(f"Unexpected {family} text or vision architecture")
    vision_defaults = {**_VISION_DEFAULTS, "attention_bias": False, "tokens_per_second": None}
    if ocr:
        image, video = 59280, 59281
        vision_defaults.update(hidden_size=1024, out_hidden_size=1536, intermediate_size=4096, num_heads=16)
        if text.get("attention_bias") or text.get("sliding_window"):
            raise ValueError("GLM-OCR uses full text attention with bias-free projections")
        draft = text.get("num_nextn_predict_layers", 0)
        if type(draft) is not int or draft not in (0, 1):
            raise ValueError("Expected zero or one GLM-OCR draft layer")
        text = {**text, "attention_bias": False, "num_nextn_predict_layers": draft}
    else:
        if moe:
            image, video = 151363, 151364
            vision_defaults["intermediate_size"] = 10944
            text = {
                "hidden_size": _GLM4_MOE_DEFAULTS["hidden_size"],
                "num_attention_heads": _GLM4_MOE_DEFAULTS["num_attention_heads"], "head_dim": 128, **text,
            }
        else:
            image, video = 151343, 151344
            text = {
                "hidden_size": 4096, "intermediate_size": 13696, "num_hidden_layers": 40,
                "num_attention_heads": 32, "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 151552,
                **text,
            }
        width = _positive_int(text["hidden_size"], "hidden_size")
        heads = _positive_int(text["num_attention_heads"], "num_attention_heads")
        if text.get("head_dim") is None:
            if width % heads:
                raise ValueError("GLM-4V requires whole attention heads")
            text["head_dim"] = width // heads
        text.setdefault("attention_bias", True)
    vision = {**vision_defaults, **vision}
    vision["rope_parameters"] = {"rope_theta": 10000.0, **(vision.get("rope_parameters") or {})}
    if text.get("hidden_size") != vision["out_hidden_size"]:
        raise ValueError(f"{family} merged patch width must match the decoder width")
    tied = bool(config.get("tie_word_embeddings") or text.get("tie_word_embeddings"))
    text.update(tie_word_embeddings=tied, quantization_config=config.get("quantization_config"))
    return {
        "image_token_id": image, "video_token_id": video, **config, "tie_word_embeddings": tied,
        "text_config": text, "vision_config": vision,
    }


def glm_multimodal_text_config(config, sections, factor):
    rope = dict(rotary_parameters(config))
    sections = tuple(rope.pop("mrope_section", sections))
    rope.setdefault("partial_rotary_factor", config.get("partial_rotary_factor", factor))
    settings = {"use_cache": True, **config, "rope_parameters": rope}
    settings.pop("rope_scaling", None)
    return settings, sections


def glm4v_moe_text_config(config):
    if config.get("num_nextn_predict_layers") or config.get("num_mtp_layers"):
        raise ValueError("GLM-4V MoE checkpoints use the main decoder without draft layers")
    if config.get("use_qk_norm") or config.get("qk_layernorm"):
        raise ValueError("GLM-4V MoE uses grouped attention without query or key normalization")
    config = {"head_dim": 128, "num_nextn_predict_layers": 0, **config}
    configured = config.pop("num_local_experts", None)
    if configured is not None:
        if config.get("n_routed_experts", configured) != configured:
            raise ValueError("Conflicting GLM-4V MoE expert counts")
        config["n_routed_experts"] = configured
    return config


def glm4v_headless_config(config):
    if config.get("model_type") != "glm4v_moe_text" or config.get("architectures") not in (
        None, [], ["Glm4vMoeTextModel"],
    ):
        raise ValueError("Expected a headless GLM-4V MoE text checkpoint")
    if "vision_config" in config or "text_config" in config:
        raise ValueError("Expected a flat GLM-4V MoE text config")
    return {"attention_bias": True, **config, "model_type": "glm4_moe", "architectures": None}


def glm4_moe_config(config):
    settings = {**_GLM4_MOE_DEFAULTS, **config}
    if settings.get("head_dim") is None:
        settings["head_dim"] = _positive_int(settings["hidden_size"], "hidden_size") // _positive_int(
            settings["num_attention_heads"], "num_attention_heads"
        )
    settings.setdefault("num_nextn_predict_layers", settings.get("num_mtp_layers", 1))
    mtp = settings["num_nextn_predict_layers"]
    if type(mtp) is not int or mtp < 0:
        raise ValueError("Invalid GLM-4 MoE MTP layer count")
    if settings.get("sliding_window") is not None:
        raise ValueError("GLM-4 MoE requires full causal attention")
    return settings


def glm_config(config):
    if config.get("mlp_bias"):
        raise ValueError("GLM requires bias-free feedforward projections")
    config = {
        "num_key_value_heads": 2,
        "head_dim": 128,
        "attention_bias": True,
        "rms_norm_eps": 1.5625e-7,
        **config,
    }
    return config
