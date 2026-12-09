# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for dense text decoders."""

import math

from .activations import ACT2FN
from .model_config import _positive_float, _positive_int


def doge_config(config):
    config = dict(config)
    if config.get("is_moe", False):
        raise ValueError("Standalone Doge requires the dense checkpoint layout")
    if config.get("sliding_window") is not None:
        raise ValueError("Standalone Doge requires full-history value-dependent attention")
    _positive_int(config.setdefault("keep_window_size", 2048), "keep_window_size")
    config.setdefault("attention_bias", False)
    return config


def bitnet_config(config):
    config = {
        "hidden_size": 2560, "intermediate_size": 6912, "num_attention_heads": 20,
        "num_key_value_heads": 5, "num_hidden_layers": 30, "vocab_size": 128256,
        "rms_norm_eps": 1e-5, "hidden_act": "relu2", "rope_theta": 500000., "bitnet_online": False, **config,
    }
    head_dim = config.get("head_dim")
    if (type(config["bitnet_online"]) is not bool or config["hidden_act"] not in ACT2FN
            or config.get("sliding_window") is not None
            or (head_dim is not None and head_dim * config["num_attention_heads"] != config["hidden_size"])):
        raise ValueError("Unsupported BitNet attention, activation or online mode")
    config["_attn_implementation"] = config.get("_attn_implementation") or "eager"
    return config


def internlm2_config(config):
    config = dict(config)
    if type(config.setdefault("bias", True)) is not bool:
        raise ValueError("InternLM2 bias must be a boolean")
    if config.get("sliding_window") is not None or config.get("mlp_bias"):
        raise ValueError("InternLM2 requires full attention and bias-free MLP projections")
    config.setdefault("rms_norm_eps", 1e-6)
    return config


def starcoder2_config(config):
    config = config.copy()
    bias = config.setdefault("use_bias", True)
    if type(bias) is not bool:
        raise ValueError("use_bias must be a boolean")
    config["attention_bias"] = bias
    config.setdefault("tie_word_embeddings", True)
    config.setdefault("num_key_value_heads", 2)
    config["norm_epsilon"] = _positive_float(config.setdefault("norm_epsilon", 1e-5), "norm_epsilon")
    config.setdefault("hidden_act", "gelu_pytorch_tanh")
    return config


def baichuan_config(config):
    settings = {
        "vocab_size": 125696,
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        **config,
    }
    if settings.get("position_embedding_type") is None:
        settings["position_embedding_type"] = "alibi" if settings["hidden_size"] == 5120 else "rope"
    if settings.get("normalize_lm_head") is None:
        settings["normalize_lm_head"] = settings["vocab_size"] == 125696
    if (
        settings["position_embedding_type"] not in ("rope", "alibi")
        or type(settings["normalize_lm_head"]) is not bool
    ):
        raise ValueError("Invalid Baichuan positional encoding or head normalization")
    if settings.get("num_key_value_heads", settings["num_attention_heads"]) != settings[
        "num_attention_heads"
    ] or any(
        settings.get(k)
        for k in ("attention_bias", "mlp_bias", "sliding_window", "rope_scaling", "rope_parameters")
    ):
        raise ValueError("Baichuan requires full bias-free fused-QKV attention")
    _positive_int(settings["max_position_embeddings"], "max_position_embeddings")
    if settings.get("architectures") == ["BaiChuanForCausalLM"]:
        settings["architectures"] = ["BaichuanForCausalLM"]
    return settings


def nanochat_config(config):
    settings = {
        "vocab_size": 50304, "hidden_size": 768, "intermediate_size": 8192,
        "num_hidden_layers": 12, "num_attention_heads": 6,
        "rms_norm_eps": 1e-6, "hidden_act": "relu2", "final_logit_softcapping": 15.0,
        **config,
    }
    cap = settings["final_logit_softcapping"]
    if cap is not None:
        _positive_float(cap, "final_logit_softcapping")
    if settings.get("mlp_bias"):
        raise ValueError("NanoChat requires bias-free MLP projections")
    return settings


def hyperclovax_config(config):
    if type(config.get("use_post_norm", True)) is not bool:
        raise ValueError("use_post_norm must be boolean")
    for name in ("residual_multiplier", "embedding_multiplier", "logits_scaling", "attention_multiplier"):
        value = config.get(name, 1.0)
        if name == "attention_multiplier" and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
    return {
        "attention_multiplier": None, "embedding_multiplier": 1.0, "logits_scaling": 1.0,
        "residual_multiplier": 1.0, "use_post_norm": True, "rms_norm_eps": 1e-6,
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_hidden_layers": 32,
        "vocab_size": 32000,
        "num_attention_heads": 32,
        **config,
    }


def instella_config(config):
    settings = {
        "vocab_size": 50304, "hidden_size": 4096, "intermediate_size": 11008,
        "num_hidden_layers": 32, "num_attention_heads": 32, "rms_norm_eps": 1e-5,
        **config,
    }
    width = _positive_int(settings["hidden_size"], "hidden_size")
    heads = _positive_int(settings["num_attention_heads"], "num_attention_heads")
    if width % heads or settings.get("head_dim", width // heads) != width // heads:
        raise ValueError("Instella derives head_dim from hidden_size and num_attention_heads")
    if settings.get("mlp_bias") or settings.get("sliding_window") is not None:
        raise ValueError("Instella requires bias-free MLP projections and full causal attention")
    return settings


def mobilellm_config(config):
    settings = {
        "vocab_size": 32000, "hidden_size": 576, "intermediate_size": 1536,
        "num_hidden_layers": 30, "num_attention_heads": 9, "num_key_value_heads": 3,
        "rms_norm_eps": 1e-5, "share_embedding": True, "layer_sharing": False,
        **config,
    }
    for name in ("share_embedding", "layer_sharing", "tie_word_embeddings"):
        if type(settings.get(name, False)) is not bool:
            raise ValueError(f"MobileLLM {name} must be a boolean")
    settings["tie_word_embeddings"] = settings["share_embedding"] or settings.get("tie_word_embeddings", False)
    return settings


def seed_oss_config(config):
    if type(config.get("attention_out_bias", False)) is not bool:
        raise ValueError("attention_out_bias must be boolean")
    return {
        "vocab_size": 155136,
        "hidden_size": 4096,
        "intermediate_size": 27648,
        "num_hidden_layers": 64,
        "num_attention_heads": 80,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "attention_bias": True,
        **config,
    }


def ricursive_config(config):
    config = {
        "rms_norm_eps": 1e-6, "ffn_clamp_threshold": None, "embed_scale": None,
        "sliding_window": 1024, "use_gated_attention": True, "gate_full_precision": True,
        "use_valres": False, "mlp_chunk_size": 2048, **config,
    }
    count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
    if config.get("layer_types") is None:
        config["layer_types"] = ["full_attention" if i % 5 == 4 else "sliding_attention" for i in range(count)]
    for name in ("use_gated_attention", "gate_full_precision", "use_valres"):
        if type(config[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    if type(config["mlp_chunk_size"]) is not int or config["mlp_chunk_size"] < 0:
        raise ValueError("mlp_chunk_size must be a nonnegative integer")
    if config.get("embed_scale") is not None:
        _positive_float(config["embed_scale"], "embed_scale")
    if config.get("ffn_clamp_threshold"):
        _positive_float(config["ffn_clamp_threshold"], "ffn_clamp_threshold")
    if any(config.get(name) for name in ("attention_bias", "mlp_bias", "vision_config")):
        raise ValueError("Ripple requires a bias-free text decoder")
    return config
