# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for Llama variants."""

from .model_config import _positive_int


def _llama_config(config, family, architecture, defaults):
    if config.get("model_type") != family:
        raise ValueError(f"Expected model_type={family!r}")
    if config.get("architectures") and config["architectures"] not in ([architecture], ["LlamaForCausalLM"]):
        raise ValueError(f"Unsupported {family} architecture {config['architectures']!r}")
    return {**defaults, **config, "model_type": "llama", "architectures": ["LlamaForCausalLM"]}


def internlm3_config(config):
    settings = _llama_config(
        config,
        "internlm3",
        "InternLM3ForCausalLM",
        {
            "vocab_size": 128512,
            "hidden_size": 4096,
            "intermediate_size": 10240,
            "num_hidden_layers": 48,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
        },
    )
    for source, target in (("qkv_bias", "attention_bias"), ("bias", "mlp_bias")):
        if source in config and target in config and config[source] != config[target]:
            raise ValueError(f"Conflicting InternLM3 settings {source} and {target}")
        settings[target] = config.get(source, config.get(target, False))
    if settings["attention_bias"] != settings["mlp_bias"]:
        raise ValueError("InternLM3 requires qkv_bias and bias to agree")
    return settings


def iquestcoder_config(config):
    return _llama_config(
        config,
        "iquestcoder",
        "IQuestCoderForCausalLM",
        {
            "vocab_size": 76800,
            "hidden_size": 5120,
            "intermediate_size": 27648,
            "num_hidden_layers": 80,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
        },
    )


def emu3_config(config):
    family = config.get("model_type")
    if family not in ("Emu3", "emu3_text_model") or any(key in config for key in ("vq_config", "text_config")):
        raise ValueError("Emu3 requires a standalone discrete-token checkpoint")
    if config.get("architectures") and config["architectures"] != ["Emu3ForCausalLM"]:
        raise ValueError("Emu3 requires an Emu3ForCausalLM checkpoint")
    settings = _llama_config(config, family, "Emu3ForCausalLM", {
        "vocab_size": 184622,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 9216,
        "rope_theta": 1_000_000.0,
        "rms_norm_eps": 1e-5,
    })
    return settings


def yi_config(config):
    if config.get("model_type") not in ("yi", "Yi"):
        raise ValueError("Expected a Yi checkpoint")
    return _llama_config(
        {**config, "model_type": "yi"},
        "yi",
        "YiForCausalLM",
        {
            "vocab_size": 64000,
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "rope_theta": 5_000_000,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
        },
    )


def cwm_config(config):
    if config.get("attention_bias"):
        raise ValueError("CWM requires bias-free attention projections")
    settings = {
        "vocab_size": 128256,
        "hidden_size": 6144,
        "intermediate_size": 21504,
        "num_hidden_layers": 64,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rms_norm_eps": 1e-5,
        "sliding_window": 8192,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 131072,
        **config,
    }
    if settings.get("layer_types") is None:
        count = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
        settings["layer_types"] = ["full_attention" if i % 4 == 0 else "sliding_attention" for i in range(count)]
    if settings.get("rope_parameters") is None and settings.get("rope_scaling") is None:
        settings["rope_parameters"] = {
            "rope_type": "llama3",
            "rope_theta": 1000000.0,
            "factor": 16.0,
            "original_max_position_embeddings": 8192,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
        }
    return settings


def mllama_text_config(config):
    cfg = {
        "vocab_size": 128256,
        "hidden_size": 4096,
        "num_hidden_layers": 40,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 14336,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "cross_attention_layers": [3, 8, 13, 18, 23, 28, 33, 38],
        **config,
    }
    if cfg.get("tie_word_embeddings"):
        raise ValueError("Mllama uses eight additional input-only embeddings and requires an untied head")
    return cfg


def mllama_modal_configs(config):
    if config.get("model_type") != "mllama" or config.get("architectures") not in (
        None,
        [],
        ["MllamaForConditionalGeneration"],
    ):
        raise ValueError("Expected an Mllama conditional generation checkpoint")
    text = {
        "hidden_size": 4096,
        **config.get("text_config", {}),
        "model_type": "mllama_text_model",
        "quantization_config": config["quantization_config"],
    }
    vision = {
        "hidden_size": 1280,
        "hidden_act": "gelu",
        "num_hidden_layers": 32,
        "num_global_layers": 8,
        "attention_heads": 16,
        "num_channels": 3,
        "intermediate_size": 5120,
        "vision_output_dim": 7680,
        "image_size": 448,
        "patch_size": 14,
        "norm_eps": 1e-5,
        "max_num_tiles": 4,
        "intermediate_layers_indices": [3, 7, 15, 23, 30],
        **config.get("vision_config", {}),
    }
    vision["max_aspect_ratio_id"] = (
        len(vision["supported_aspect_ratios"]) if vision.get("supported_aspect_ratios") is not None else 8
    )
    vision.setdefault("num_attention_heads", vision["attention_heads"])
    return text, vision
