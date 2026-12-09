# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for dense text decoders."""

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
