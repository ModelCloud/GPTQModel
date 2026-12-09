# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for OCR decoders."""

from .activations import ACT2FN
from .deepseek_config import _validate_groups, expert_layer_config
from .model_config import _positive_float, _positive_int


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


def ocr_sam_config(config, model_type="got_ocr2_vision", family="GOT-OCR2"):
    if config is not None and not isinstance(config, dict):
        raise ValueError(f"Expected a {family} vision configuration")
    vision = {
        "hidden_size": 768, "output_channels": 256, "num_hidden_layers": 12, "num_attention_heads": 12,
        "num_channels": 3, "image_size": 1024, "patch_size": 16, "hidden_act": "gelu", "layer_norm_eps": 1e-6,
        "qkv_bias": True, "use_abs_pos": True, "use_rel_pos": True, "window_size": 14,
        "global_attn_indexes": (2, 5, 8, 11), "mlp_dim": 3072, **(config or {}),
    }
    if vision.get("model_type") not in (None, "", model_type):
        raise ValueError(f"Expected a {family} vision configuration")
    for field in (
        "hidden_size", "output_channels", "num_hidden_layers", "num_attention_heads", "num_channels",
        "image_size", "patch_size", "mlp_dim",
    ):
        _positive_int(vision[field], f"vision_config.{field}")
    _positive_float(vision["layer_norm_eps"], "vision_config.layer_norm_eps")
    if vision["image_size"] % vision["patch_size"] or vision["hidden_size"] % vision["num_attention_heads"]:
        raise ValueError(f"{family} image and attention dimensions must divide into whole patches and heads")
    if type(vision["window_size"]) is not int or vision["window_size"] < 0:
        raise ValueError(f"{family} window_size must be a nonnegative integer")
    indexes = vision["global_attn_indexes"]
    if not isinstance(indexes, (list, tuple)) or any(type(index) is not int or index < 0 for index in indexes):
        raise ValueError(f"{family} global_attn_indexes must contain nonnegative integers")
    for field in ("qkv_bias", "use_abs_pos", "use_rel_pos"):
        if type(vision[field]) is not bool:
            raise ValueError(f"{family} {field} must be a boolean")
    if vision["hidden_act"] not in ACT2FN:
        raise ValueError(f"Unsupported {family} vision activation")
    return vision


def unlimited_ocr_text_config(config):
    raw = config.get("text_config", config.get("language_config"))
    if not isinstance(raw, dict):
        raise ValueError("Unlimited-OCR requires a text configuration")
    text = {key: value for key, value in raw.items() if key not in ("architectures", "auto_map", "model_type")}
    window = text.pop("sliding_window", config.get("sliding_window", text.get("sliding_window_size", 128)))
    window = _positive_int(window, "Unlimited-OCR sliding_window")
    schedule = text.pop("layer_types", None)
    options = deepseek_ocr2_text_config(dict(config, text_config=text), False)
    depth = options["num_hidden_layers"]
    if schedule is None:
        schedule = ["reference_sliding_attention"] * depth
    if not isinstance(schedule, (list, tuple)) or len(schedule) != depth or any(
        kind not in ("full_attention", "reference_sliding_attention") for kind in schedule
    ):
        raise ValueError("Unlimited-OCR requires one supported attention type per text layer")
    options["reference_window"] = window
    options["reference_layers"] = tuple(kind == "reference_sliding_attention" for kind in schedule)
    return options


def unlimited_ocr_vision_configs(vision):
    if not isinstance(vision, dict):
        raise ValueError("Unlimited-OCR requires a vision configuration")
    sam_options = vision.get("sam_config")
    clip_options = vision.get("encoder_config")
    if vision.get("model_type") == "vision":
        widths = vision.get("width", {})
        sam_source = widths.get("sam_vit_b", {})
        clip_source = widths.get("clip-l-14-224", {})
        sam_options = {"image_size": vision.get("image_size", 1024), **{
            target: sam_source[source] for source, target in (
                ("width", "hidden_size"), ("heads", "num_attention_heads"), ("layers", "num_hidden_layers"),
                ("downsample_channels", "downsample_channels"), ("global_attn_indexes", "global_attn_indexes"),
            ) if source in sam_source
        }}
        clip_options = {target: clip_source[source] for source, target in (
            ("width", "hidden_size"), ("heads", "num_attention_heads"), ("layers", "num_hidden_layers"),
            ("image_size", "image_size"), ("patch_size", "patch_size"),
        ) if source in clip_source}
    sam = ocr_sam_config(sam_options, "unlimited_ocr_sam_vision_model", "Unlimited-OCR")
    clip = {
        "hidden_size": 1024, "intermediate_size": 4096, "num_hidden_layers": 24, "num_attention_heads": 16,
        "image_size": 224, "patch_size": 14, "hidden_act": "quick_gelu", "layer_norm_eps": 1e-5,
        **(clip_options or {}),
    }
    return sam, clip
