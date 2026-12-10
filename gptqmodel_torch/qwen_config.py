# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize standalone Qwen text and multimodal checkpoint configurations."""

from .dimensions import model_dimensions
from .model_config import _positive_float, _positive_int, _rope_config, rotary_parameters


QWEN_HEAD_DEFAULTS = {
    "head_dim": 256,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_conv_kernel_dim": 4,
}


def qwen_hybrid_config(config, architectures):
    config = {"attention_bias": False, "norm_topk_prob": True, "decoder_sparse_step": 1, "tie_word_embeddings": False, **config}
    family = config.get("model_type")
    if family not in architectures or config.get("architectures") not in (
        None,
        [],
        [architectures[family]],
    ):
        raise ValueError("Expected a Qwen3-Next or Qwen3.5 text causal LM")
    if config.get("hidden_act", "silu") != "silu" or config.get("mlp_bias"):
        raise ValueError("Qwen hybrid requires a bias-free SiLU feed-forward network")
    _positive_float(config.setdefault("rms_norm_eps", 1e-6), "rms_norm_eps")
    for name in ("vocab", "hidden_size", "num_attention_heads", "num_key_value_heads"):
        _positive_int(config.get(name), name)
    for name, default in QWEN_HEAD_DEFAULTS.items():
        _positive_int(config.setdefault(name, default), name)
    if (
        config["linear_num_value_heads"] % config["linear_num_key_heads"]
        or config["num_attention_heads"] % config["num_key_value_heads"]
    ):
        raise ValueError("Qwen hybrid requires integral grouped query and delta head ratios")
    count = _positive_int(config["layers_hidden"], "layers_hidden")
    if config.get("layer_types") is None:
        interval = _positive_int(config.get("full_attention_interval", 4), "full_attention_interval")
        config["layer_types"] = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(count)
        ]
    if len(config["layer_types"]) != count or set(config["layer_types"]) - {"full_attention", "linear_attention"}:
        raise ValueError("Expected a full/linear attention type for every Qwen hybrid layer")
    config.setdefault("num_experts", {"qwen3_next": 512, "qwen3_5_text": 0, "qwen3_5_moe_text": 256}[family])
    if type(config["num_experts"]) is not int or config["num_experts"] < 0:
        raise ValueError("num_experts must be a nonnegative integer")
    if family == "qwen3_5_text" and config["num_experts"]:
        raise ValueError("Expected a dense Qwen3.5 text config")
    if config["num_experts"]:
        config.setdefault("moe_intermediate_size", 512)
        config.setdefault("shared_expert_intermediate_size", 512)
        k = _positive_int(
            config.setdefault("num_experts_per_tok", 10 if family == "qwen3_next" else 8), "num_experts_per_tok"
        )
        if k > config["num_experts"]:
            raise ValueError("num_experts_per_tok exceeds num_experts")
    if type(config["norm_topk_prob"]) is not bool:
        raise ValueError("norm_topk_prob must be a boolean")
    if config.get("mlp_only_layers") is None:
        config["mlp_only_layers"] = []
    if not isinstance(config["mlp_only_layers"], list) or any(
        type(i) is not int or not 0 <= i < count for i in config["mlp_only_layers"]
    ):
        raise ValueError("mlp_only_layers must contain valid layer indices")
    _positive_int(config["decoder_sparse_step"], "decoder_sparse_step")
    rope = rotary_parameters(config)
    rotary_dim = int(
        config["head_dim"] * rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 0.25))
    )
    if not 0 < rotary_dim <= config["head_dim"] or rotary_dim % 2:
        raise ValueError("Expected a positive even partial rotary width")
    sections = rope.get("mrope_section", [24, 20, 20])
    if (
        not isinstance(sections, (list, tuple))
        or len(sections) != 3
        or any(type(n) is not int or n < 0 for n in sections)
    ):
        raise ValueError("mrope_section must contain three nonnegative integer widths")
    scaling = {key: value for key, value in rope.items() if key not in {
        "mrope_section", "mrope_interleaved", "partial_rotary_factor",
    }}
    rotary = _rope_config({**config, "rope_parameters": scaling, "partial_rotary_factor": 1.0})
    return config, rotary_dim, sections, rotary


_QWEN_AUDIO_DEFAULTS = {
    "d_model": 1280,
    "encoder_ffn_dim": 5120,
    "encoder_attention_heads": 20,
    "layers_hidden": 32,
    "num_mel_bins": 128,
    "max_source_positions": 1500,
    "activation_function": "gelu",
}


def qwen2_audio_config(config):
    config = model_dimensions(config)
    if config.get("model_type") != "qwen2_audio" or config.get("architectures") not in (
        None,
        [],
        ["Qwen2AudioForConditionalGeneration"],
    ):
        raise ValueError("Expected Qwen2AudioForConditionalGeneration")
    audio = {**_QWEN_AUDIO_DEFAULTS, **(config.get("audio_config") or {})}
    text = {
        "model_type": "qwen2",
        "hidden_size": 4096,
        "intermediate_size": 22016,
        "layers_hidden": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "vocab": 151936,
        **(config.get("text_config") or {}),
    }
    if text["model_type"] != "qwen2" or audio.get("model_type", "qwen2_audio_encoder") != "qwen2_audio_encoder":
        raise ValueError("Qwen2-Audio requires the Qwen2 text and Qwen2-Audio encoder configurations")
    # Qwen2AudioForConditionalGeneration owns a separate output head,
    # including checkpoints whose nested text config requests tying.
    text["tie_word_embeddings"] = False
    text["quantization_config"] = config.get("quantization_config")
    audio_token = config.get("audio_token_index", config.get("audio_token_id", 151646))
    pad_token = config.get("pad_token_id") or text.get("pad_token_id") or 0
    normalized = {
        **config, "audio_config": audio, "text_config": text, "audio_token_index": audio_token, "pad_token_id": pad_token,
    }
    normalized.pop("audio_token_id", None)
    return normalized


_WINDOWED_VISION_DEFAULTS = {
    "hidden_size": 3584,
    "out_hidden_size": 3584,
    "intermediate_size": 3420,
    "num_heads": 16,
    "layers_hidden": 32,
    "patch_size": 14,
    "temporal_patch_size": 2,
    "spatial_merge_size": 2,
    "in_channels": 3,
    "hidden_act": "silu",
    "window_size": 112,
    "fullatt_block_indexes": (7, 15, 23, 31),
}


def qwen_vision_config(config, **defaults):
    vision = {**_WINDOWED_VISION_DEFAULTS, **defaults, **config}
    vision["rope_parameters"] = {"rope_theta": 10000.0, **(vision.get("rope_parameters") or {})}
    return vision


def qwen3_vision_config(config, **defaults):
    return {
        "layers_hidden": 27, "hidden_size": 1152, "hidden_act": "gelu_pytorch_tanh", "intermediate_size": 4304,
        "num_heads": 16, "in_channels": 3, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
        "out_hidden_size": 3584, "num_position_embeddings": 2304, "deepstack_visual_indexes": [8, 16, 24],
        **defaults, **config,
    }


def qwen2_vl_text_config(config, family):
    text = {
        "hidden_size": 8192,
        "intermediate_size": 29568,
        "layers_hidden": 80,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-5,
        "vocab": 152064,
    }
    # Original Qwen2-VL configs stored text fields on the composite.
    text.update(
        {k: v for k, v in config.items() if k not in {"model_type", "vision_config", "architectures", "text_config"}}
    )
    text.update(config.get("text_config") or {})
    if text.get("model_type") not in (None, family, family + "_text", "qwen2"):
        raise ValueError(f"Unexpected text backbone in {family}")
    text["model_type"] = "qwen2"
    text["quantization_config"] = config.get("quantization_config")
    text.pop("architectures", None)
    rotary = dict(rotary_parameters(text))
    rotary.setdefault("rope_theta", text.get("rope_theta", 1000000.0))
    rotary.setdefault("mrope_section", [16, 24, 24])
    if rotary.get("type") == "mrope" or rotary.get("rope_type") == "mrope":
        rotary.pop("type", None)
        rotary["rope_type"] = "default"
    text["rope_parameters"] = rotary
    text.pop("rope_scaling", None)
    return text


def qwen2_vl_headless_config(config):
    families = {"qwen2_vl_text": "Qwen2VLTextModel", "qwen2_5_vl_text": "Qwen2_5_VLTextModel"}
    family = config["model_type"]
    if family not in families or config.get("architectures") not in (None, [], [families[family]]):
        raise ValueError("Expected a headless Qwen2-VL text checkpoint")
    if "vision_config" in config or "text_config" in config:
        raise ValueError("Expected a flat Qwen2-VL text config")
    text = qwen2_vl_text_config(config, family.removesuffix("_text"))
    text.setdefault("use_cache", True)
    return text


def qwen2_vl_config(config, family, architecture):
    config = model_dimensions(config)
    if config.get("model_type") != family or config.get("architectures") not in (None, [], [architecture]):
        raise ValueError(f"Expected a {architecture} checkpoint")
    config = {"image_token_id": 151655, "video_token_id": 151656, **config}
    text = qwen2_vl_text_config(config, family)
    text["tie_word_embeddings"] = bool(config.get("tie_word_embeddings") or text.get("tie_word_embeddings"))
    windowed = family == "qwen2_5_vl"
    vision = qwen_vision_config(
        config.get("vision_config") or {}, embed_dim=1280, mlp_ratio=4,
        hidden_act="silu" if windowed else "quick_gelu",
    )
    if vision.get("model_type") not in (None, family, family + "_vision"):
        raise ValueError(f"Unexpected vision backbone in {family}")
    if windowed:
        vision.setdefault("tokens_per_second", 4)
    return {**config, "vision_config": vision, "text_config": text}


def _omni_audio_config(config, text_width):
    settings = {**_QWEN_AUDIO_DEFAULTS, "n_window": 100, "output_dim": text_width, **config}
    width = _positive_int(settings["d_model"], "audio d_model")
    if (
        width < 4 or width % 2 or settings["output_dim"] != text_width
        or settings.get("model_type") not in (None, "qwen2_5_omni_audio_encoder")
    ):
        raise ValueError("Qwen2.5-Omni requires its chunked audio encoder and the text output width")
    window = _positive_int(settings["n_window"], "audio n_window")
    max_positions = _positive_int(settings["max_source_positions"], "audio max_source_positions")
    if window > max_positions:
        raise ValueError("Audio chunks exceed the sinusoidal position table")
    return settings


def _omni_marker_config(thinker, vocab_size):
    thinker = dict(thinker)
    markers = []
    for modality, default in (("audio", 151646), ("image", 151655), ("video", 151656)):
        alias = thinker.pop(f"{modality}_token_index", default)
        markers.append(thinker.setdefault(f"{modality}_token_id", alias))
    for key, default in (("audio_start_token_id", 151647), ("audio_end_token_id", 151648),
                         ("vision_start_token_id", 151652), ("vision_end_token_id", 151653)):
        markers.append(thinker.setdefault(key, default))
    if any(type(token) is not int or not 0 <= token < vocab_size for token in markers) or len(set(markers)) != len(markers):
        raise ValueError("Qwen Omni marker IDs must be distinct tokens in the text vocabulary")
    thinker["position_id_per_seconds"] = _positive_float(thinker.get("position_id_per_seconds", 25), "position_id_per_seconds")
    return thinker


def qwen25_omni_config(config):
    config = model_dimensions(config)
    if config.get("model_type") != "qwen2_5_omni" or config.get("architectures") not in (
        None, [], ["Qwen2_5OmniModel"], ["Qwen2_5OmniForConditionalGeneration"],
    ):
        raise ValueError("Expected a Qwen2.5-Omni checkpoint")
    thinker = config["thinker_config"]
    raw_text = thinker["text_config"]
    raw_vision = thinker["vision_config"]
    text = qwen2_vl_text_config({"text_config": raw_text, "quantization_config": config.get("quantization_config")},
                        "qwen2_5_omni")
    text["rms_norm_eps"] = raw_text.get("rms_norm_eps", 1e-6)
    text.setdefault("tie_word_embeddings", False)
    thinker = _omni_marker_config(thinker, text["vocab"])
    width = text["hidden_size"]
    vision = qwen_vision_config(raw_vision, out_hidden_size=width)
    if vision["out_hidden_size"] != width or vision.get("model_type") not in (None, "qwen2_5_omni_vision_encoder"):
        raise ValueError("Qwen2.5-Omni requires its windowed vision encoder and the text output width")
    thinker.update(text_config=text, vision_config=vision, audio_config=_omni_audio_config(thinker["audio_config"], width))
    return {**config, "thinker_config": thinker}


def qwen3_omni_config(config):
    config = model_dimensions(config)
    if config.get("model_type") != "qwen3_omni_moe" or config.get("architectures") not in (
        None, [], ["Qwen3OmniMoeForConditionalGeneration"],
    ):
        raise ValueError("Expected a Qwen3-Omni checkpoint")
    thinker = config["thinker_config"]
    if thinker.get("model_type") not in (None, "qwen3_omni_moe_thinker"):
        raise ValueError("Expected a Qwen3-Omni thinker configuration")
    text = {
        "hidden_size": 2048, "intermediate_size": 768, "layers_hidden": 48, "num_attention_heads": 32,
        "num_key_value_heads": 4, "vocab": 152064, "head_dim": 128, "norm_topk_prob": True,
        **thinker["text_config"],
    }
    if text.get("model_type") not in (None, "qwen3_omni_moe_text"):
        raise ValueError("Expected a Qwen3-Omni thinker text decoder")
    rope = dict(rotary_parameters(text))
    if rope.pop("interleaved", True) is not True or rope.get("mrope_interleaved", True) is not True:
        raise ValueError("Qwen3-Omni requires interleaved multimodal rotary positions")
    rope.setdefault("rope_theta", text.get("rope_theta", 1000000.0))
    text.update(model_type="qwen3_moe", architectures=None, rope_parameters=rope,
                quantization_config=config.get("quantization_config"))
    text.setdefault("tie_word_embeddings", thinker.get("tie_word_embeddings", False))
    thinker = _omni_marker_config(thinker, text["vocab"])
    width = text["hidden_size"]
    vision = qwen3_vision_config(thinker["vision_config"], out_hidden_size=width)
    audio = {
        **_QWEN_AUDIO_DEFAULTS, "downsample_hidden_size": 480, "output_dim": width,
        "n_window": 50, "n_window_infer": 800, "conv_chunksize": 500,
        **thinker["audio_config"],
    }
    if vision["out_hidden_size"] != width or vision.get("model_type") not in (None, "qwen3_omni_moe_vision_encoder"):
        raise ValueError("Qwen3-Omni vision output must match the thinker width")
    if audio["output_dim"] != width or audio.get("model_type") not in (None, "qwen3_omni_moe_audio_encoder"):
        raise ValueError("Qwen3-Omni audio output must match the thinker width")
    for key in ("d_model", "num_mel_bins", "n_window", "n_window_infer", "conv_chunksize", "max_source_positions",
                "downsample_hidden_size", "layers_hidden", "encoder_attention_heads", "encoder_ffn_dim"):
        _positive_int(audio[key], f"audio {key}")
    if (audio["d_model"] < 4 or audio["d_model"] % 2 or audio["n_window_infer"] < 2 * audio["n_window"]
            or audio["max_source_positions"] < (2 * audio["n_window"] + 7) // 8):
        raise ValueError("Invalid Qwen3-Omni audio position or attention window dimensions")
    thinker.update(text_config=text, vision_config=vision, audio_config=audio)
    return {**config, "thinker_config": thinker}


def qwen2_moe_config(config):
    config = config.copy()
    config.setdefault("num_experts", 60)
    config.setdefault("num_experts_per_tok", 4)
    config.setdefault("moe_intermediate_size", 1408)
    config.setdefault("num_key_value_heads", 16)
    _positive_int(config.setdefault("shared_expert_intermediate_size", 5632), "shared_expert_intermediate_size")
    if config.get("layer_types") is None:
        limit = config.get("max_window_layers", 28)
        if type(limit) is not int or limit < 0:
            raise ValueError("max_window_layers must be a nonnegative integer")
        config["layer_types"] = [
            "sliding_attention"
            if config.get("use_sliding_window") and i % 2 == 0 and i < limit
            else "full_attention"
            for i in range(config["layers_hidden"])
        ]
    return config


def qwen3_moe_config(config):
    config = dict(config)
    count = config.setdefault("num_local_experts", config.get("num_experts", 128))
    if type(count) is not int or count < 0 or config.get("num_experts", count) != count:
        raise ValueError("Qwen3MoE expert count must be a consistent nonnegative integer")
    top_k = _positive_int(config.setdefault("num_experts_per_tok", 8), "num_experts_per_tok")
    if count and top_k > count:
        raise ValueError("num_experts_per_tok exceeds num_local_experts")
    _positive_int(config.setdefault("decoder_sparse_step", 1), "decoder_sparse_step")
    _positive_int(config.setdefault("moe_intermediate_size", 768), "moe_intermediate_size")
    if type(config.setdefault("norm_topk_prob", False)) is not bool:
        raise ValueError("norm_topk_prob must be a boolean")
    if config.get("mlp_only_layers") is None:
        config["mlp_only_layers"] = []
    dense = config["mlp_only_layers"]
    if not isinstance(dense, list) or any(
        type(i) is not int or not 0 <= i < config["layers_hidden"] for i in dense
    ):
        raise ValueError("mlp_only_layers must contain valid layer indices")
    if config.get("mlp_bias"):
        raise ValueError("Qwen3MoE requires bias-free MLPs")
    sliding = config.get("use_sliding_window", False)
    if type(sliding) is not bool:
        raise ValueError("use_sliding_window must be a boolean")
    config["sliding_window"] = config.get("sliding_window", 4096) if sliding else None
    config.setdefault("num_key_value_heads", 4)
    config.setdefault("rms_norm_eps", 1e-6)
    return config


def mellum_config(config):
    config = dict(config)
    layers = _positive_int(config.get("layers_hidden"), "layers_hidden")
    if config.get("layer_types") is None:
        config["layer_types"] = ["full_attention"] * layers
    mlp_types = config.get("mlp_layer_types")
    if mlp_types is None:
        mlp_types = ["sparse"] * layers
    if not isinstance(mlp_types, list) or len(mlp_types) != layers or any(
        kind not in ("dense", "sparse") for kind in mlp_types
    ):
        raise ValueError("Mellum mlp_layer_types must declare dense or sparse for each layer")
    config["mlp_only_layers"] = [index for index, kind in enumerate(mlp_types) if kind == "dense"]
    config.setdefault("num_experts", config.get("num_local_experts", 64))
    config.setdefault("moe_intermediate_size", 896)
    config.setdefault("head_dim", 128)
    config.setdefault("norm_topk_prob", True)
    config.setdefault("use_sliding_window", True)
    config.setdefault("sliding_window", 1024)
    if config.get("rope_parameters") is None:
        config["rope_parameters"] = {
            "full_attention": {"rope_theta": 500000.0},
            "sliding_attention": {"rope_theta": 10000.0},
        }
    return config


def klear_config(config):
    shared = config.get("n_shared_experts", 1)
    if type(shared) is not int or shared < 0:
        raise ValueError("n_shared_experts must be a nonnegative integer")
    return {"norm_topk_prob": True, **config, "n_shared_experts": shared}
