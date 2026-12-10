# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for HunyuanOCR."""

from .hunyuan_patch_grid import PatchGridConfig
from .model_config import _positive_float, _positive_int


def hunyuan_ocr_text_config(config):
    source = config.get("text_config")
    if source is None:
        source = config
    elif not isinstance(source, dict) or source.get("model_type", "hunyuan_vl_text") != "hunyuan_vl_text":
        raise ValueError("Expected a HunyuanOCR text configuration")
    text = {
        "hidden_size": 1024, "intermediate_size": 3584, "layers_hidden": 24,
        "attention_heads": 16, "key_value_heads": 8,
        "rms_norm_eps": 1e-5, "hidden_act": "silu", "use_qk_norm": True, **source,
        "model_type": "hunyuan_v1_dense", "architectures": None,
        "quantization_config": config.get("quantization_config"),
    }
    if source.get("experts", 1) != 1 or source.get("is_encoder_decoder", False):
        raise ValueError("HunyuanOCR requires a dense causal language model")
    for alias, key, default in (("attention_head_dim", "head_dim", 128), ("org_vocab_size", "vocab", 120818)):
        if alias in source and key in source and source[alias] != source[key]:
            raise ValueError(f"Conflicting HunyuanOCR text aliases {alias} and {key}")
        text[key] = source.get(key, source.get(alias, default))
    rope = source.get("rope_parameters") or source.get("rope_scaling")
    if not isinstance(rope, dict):
        raise ValueError("HunyuanOCR requires four-axis rotary settings")
    rope = rope.copy()
    section = rope.pop("xdrope_section", None)
    if section is not None and rope.get("mrope_section", section) != section:
        raise ValueError("Conflicting HunyuanOCR rotary sections")
    section = rope.pop("mrope_section", section)
    if (
        not isinstance(section, (list, tuple)) or len(section) != 4
        or any(type(width) is not int or width <= 0 for width in section) or 2 * sum(section) != text["head_dim"]
    ):
        raise ValueError("HunyuanOCR rotary sections must partition half of the text head into four axes")
    kind = rope.pop("type", "default")
    kind = rope.get("rope_type", kind)
    if kind == "xdrope":
        kind = "dynamic"
    text["rope_parameters"] = {**rope, "rope_type": kind}
    return text, tuple(section)


def hunyuan_ocr_vision_config(config, text_width):
    if not isinstance(config, dict) or config.get("model_type", "hunyuan_vl_vision") != "hunyuan_vl_vision":
        raise ValueError("Expected a HunyuanOCR vision configuration")
    vision = {
        "hidden_size": 1152, "intermediate_size": 4304, "layers_hidden": 27,
        "attention_heads": 16, "channels": 3,
        "max_vit_seq_len": 65536, "interpolate_mode": "bilinear", "hidden_act": "gelu",
        "layer_norm_eps": config.get("rms_norm_eps", 1e-5), **config,
    }
    if vision.get("cat_extra_token", 1) != 1:
        raise ValueError("Unsupported HunyuanOCR vision geometry")
    return validate_patch_vision_config(vision, text_width, "HunyuanOCR")


def validate_patch_vision_config(vision, text_width, family):
    PatchGridConfig.translate(vision, "patch_grid", checkpoint=False)
    grid = vision["patch_grid"]
    for key in (
        "hidden_size", "intermediate_size", "layers_hidden", "attention_heads", "channels",
    ):
        _positive_int(vision[key], f"vision_config.{key}")
    _positive_int(grid.patch_edge, "vision_config.patch_size")
    _positive_int(grid.merge_edge, "vision_config.spatial_merge_size")
    _positive_int(grid.max_image_edge, "vision_config.max_image_size")
    vision.setdefault("max_vit_seq_len", grid.patches_per_edge ** 2)
    _positive_int(vision["max_vit_seq_len"], "vision_config.max_vit_seq_len")
    _positive_float(vision["layer_norm_eps"], "vision_config.layer_norm_eps")
    if (
        grid.max_image_edge % grid.patch_edge or vision["hidden_size"] % vision["attention_heads"]
        or grid.frames_per_patch != 1
        or vision.get("add_patchemb_bias", True) is not True
        or vision["interpolate_mode"] not in ("bilinear", "bicubic")
        or vision.get("text_hidden_size", text_width) != text_width
        or vision.get("out_hidden_size", text_width) != text_width
        or vision.get("key_value_heads", vision["attention_heads"]) != vision["attention_heads"]
    ):
        raise ValueError(f"Unsupported {family} vision geometry")
    return vision
