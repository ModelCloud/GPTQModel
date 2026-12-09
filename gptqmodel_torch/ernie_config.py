# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for ERNIE text and multimodal decoders."""

from .model_config import _positive_float, _positive_int


ERNIE45_VL_TYPES = ("ernie4_5_moe_vl", "ernie4_5_vl_moe")


def ernie45_config(config):
    bias = config.get("use_bias") is True
    if config.get("use_bias") is not None and type(config["use_bias"]) is not bool:
        raise ValueError("ERNIE use_bias must be a boolean or null")
    return {
        "tie_word_embeddings": True, "rms_norm_eps": 1e-5,
        **config, "attention_bias": bias, "mlp_bias": bias,
    }


def ernie45_moe_config(config):
    config = {
        "moe_num_experts": 64, "moe_k": 6, "moe_intermediate_size": 1536, "moe_num_shared_experts": 2,
        "moe_norm_min": 1e-12, "moe_layer_start_index": 1, "moe_layer_end_index": -1, "moe_layer_interval": 1,
        **config,
    }
    experts = _positive_int(config["moe_num_experts"], "moe_num_experts")
    if _positive_int(config["moe_k"], "moe_k") > experts:
        raise ValueError("ERNIE moe_k exceeds moe_num_experts")
    _positive_int(config["moe_intermediate_size"], "moe_intermediate_size")
    _positive_float(config["moe_norm_min"], "moe_norm_min")
    shared = config["moe_num_shared_experts"]
    if type(shared) is not int or shared < 0:
        raise ValueError("ERNIE moe_num_shared_experts must be a nonnegative integer")
    count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
    start, end = config["moe_layer_start_index"], config["moe_layer_end_index"]
    step = _positive_int(config["moe_layer_interval"], "moe_layer_interval")
    if type(start) is not int or type(end) is not int or start < 0 or end < -1:
        raise ValueError("Invalid ERNIE MoE layer schedule")
    if end == -1:
        end = count - 1
    config["moe_layers"] = tuple(range(start, min(end + 1, count), step))
    # The MoE checkpoint fixes head width to hidden_size / num_attention_heads.
    config.pop("head_dim", None)
    return config


def _vl_pair(value):
    if not isinstance(value, (list, tuple)):
        return value, value
    if len(value) != 2:
        raise ValueError("ERNIE VL requires one text and one vision setting")
    return value


def ernie_vl_expert_count(value):
    text, vision = _vl_pair(value)
    if text != vision:
        raise ValueError("ERNIE VL requires equal text and vision expert counts")
    return _positive_int(text, "moe_num_experts")


def ernie_vl_sparse_layers(values, depth):
    starts = _vl_pair(values.get("moe_layer_start_index", 1))
    ends = _vl_pair(values.get("moe_layer_end_index", -1))
    step = _positive_int(values.get("moe_layer_interval", 1), "moe_layer_interval")
    if any(type(start) is not int or start < 0 for start in starts) or any(
        type(end) is not int or end < -1 for end in ends
    ):
        raise ValueError("Invalid ERNIE VL modality layer schedule")
    schedules = [tuple(i for i in range(depth) if start <= i and (end == -1 or i <= end) and (i + 1) % step == 0)
                 for start, end in zip(starts, ends, strict=True)]
    if schedules[0] != schedules[1]:
        raise ValueError("ERNIE VL requires the same sparse layers for both modalities")
    return schedules[0]


def ernie_vl_vision_geometry(config):
    vision = dict(config.get("vision_config") or {})
    vision["hidden_size"] = vision.get("embed_dim", vision.get("hidden_size", config.get("pixel_hidden_size", 1280)))
    vision.setdefault("intermediate_size", int(vision["hidden_size"] * vision.get("mlp_ratio", 4)))
    vision.setdefault("spatial_merge_size", config.get("spatial_conv_size", 2))
    vision.setdefault("temporal_merge_size", config.get("temporal_conv_size", 2))
    return vision


def ernie45_vl_config(config):
    if config.get("model_type") not in ERNIE45_VL_TYPES or config.get("architectures") not in (
        None, [], ["Ernie4_5_VLMoeForConditionalGeneration"],
    ):
        raise ValueError("Expected an ERNIE 4.5 VL MoE conditional generation checkpoint")
    text = {
        "hidden_size": 2560, "intermediate_size": 12288, "num_hidden_layers": 28, "num_attention_heads": 20,
        "num_key_value_heads": 4, "vocab_size": 103424, "moe_intermediate_size": [1536, 512],
        "moe_num_experts": 64, "moe_num_shared_experts": 2, "moe_k": 6, "moe_norm_min": 1e-12,
        **(config.get("text_config") or config),
    }
    depth = _positive_int(text["num_hidden_layers"], "num_hidden_layers")
    experts = text["moe_num_experts"] = ernie_vl_expert_count(text["moe_num_experts"])
    if _positive_int(text["moe_k"], "moe_k") > experts:
        raise ValueError("ERNIE VL moe_k exceeds moe_num_experts")
    _positive_float(text["moe_norm_min"], "moe_norm_min")
    text["moe_intermediate_size"] = tuple(
        _positive_int(width, "moe_intermediate_size") for width in _vl_pair(text["moe_intermediate_size"])
    )
    shared = text["moe_num_shared_experts"]
    if type(shared) is not int or shared < 0:
        raise ValueError("ERNIE VL moe_num_shared_experts must be a nonnegative integer")
    schedule = text.get("mlp_layer_types")
    if schedule is None:
        sparse = ernie_vl_sparse_layers(text, depth)
    else:
        if len(schedule) != depth or any(kind not in ("dense", "sparse") for kind in schedule):
            raise ValueError("Invalid ERNIE VL MLP layer schedule")
        sparse = tuple(i for i, kind in enumerate(schedule) if kind == "sparse")
    rope = dict(text.get("rope_parameters") or text.pop("rope_scaling", None) or {})
    rope["rope_type"] = rope.pop("type", rope.get("rope_type", "default"))
    if rope["rope_type"] != "default":
        raise ValueError("Standalone ERNIE VL requires the released default mRoPE")
    rope.setdefault("rope_theta", text.get("rope_theta", 500000.0))
    rope.setdefault("mrope_section", (22, 22, 20))
    text.update(
        model_type="ernie4_5", architectures=None, moe_layers=sparse, rope_parameters=rope,
        quantization_config=config.get("quantization_config"),
        tie_word_embeddings=config.get("tie_word_embeddings", text.get("tie_word_embeddings", True)),
    )
    vision = {
        "depth": 32, "num_heads": 16, "patch_size": 14, "in_channels": 3, "rms_norm_eps": 1e-6,
        "hidden_act": "quick_gelu", **ernie_vl_vision_geometry(config),
    }
    for key in ("hidden_size", "intermediate_size", "num_heads", "patch_size", "in_channels", "depth",
                "spatial_merge_size", "temporal_merge_size"):
        _positive_int(vision[key], f"vision_config.{key}")
    return ernie45_config(text), vision
