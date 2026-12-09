# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for MiniCPM decoders."""

import math

from .model_config import _positive_int


def minicpm_config(config):
    count = config.get("num_experts", 0)
    top = config.get("num_experts_per_tok", 0)
    if (
        type(count) is not int
        or type(top) is not int
        or count < 0
        or not ((count == 0 and top == 0) or 1 <= top <= count)
    ):
        raise ValueError("MiniCPM requires 1 <= num_experts_per_tok <= num_experts with experts enabled")
    return {
        "vocab_size": 32000,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "intermediate_size": 11008,
        "tie_word_embeddings": True,
        "scale_emb": 1,
        "scale_depth": 1,
        "dim_model_base": 1,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "pretraining_tp": 1, "num_experts": count,
        **config,
    }


def minicpm3_config(config):
    settings = {
        "vocab_size": 73448,
        "hidden_size": 2560,
        "num_attention_heads": 40,
        "num_hidden_layers": 62,
        "intermediate_size": 6400,
        "tie_word_embeddings": True,
        "scale_emb": 12,
        "scale_depth": 1.4,
        "dim_model_base": 256,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "pretraining_tp": 1, "num_experts": 0,
        "kv_lora_rank": 256,
        "q_lora_rank": 768,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": 32,
        **config,
    }
    width = _positive_int(settings["hidden_size"], "hidden_size")
    heads = _positive_int(settings["num_attention_heads"], "num_attention_heads")
    layers = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
    if width % heads or settings.get("num_key_value_heads", heads) not in (None, heads):
        raise ValueError("MiniCPM3 requires a whole number of channels and one expanded KV head per query head")
    if any(settings.get(key) for key in ("num_experts", "num_experts_per_tok", "n_routed_experts")):
        raise ValueError("MiniCPM3 requires dense feed-forward layers")
    for field, default in (
        ("v_head_dim", width // heads), ("scale_depth", math.sqrt(layers)), ("dim_model_base", width),
        ("pretraining_tp", 1),
    ):
        if settings.get(field) is None:
            settings[field] = default
    for field in ("qk_nope_head_dim", "qk_rope_head_dim", "kv_lora_rank", "v_head_dim"):
        _positive_int(settings[field], field)
    if settings["q_lora_rank"] is not None:
        _positive_int(settings["q_lora_rank"], "q_lora_rank")
    # The serialized head_dim can include the unrotated query channels.
    settings["head_dim"] = settings["qk_rope_head_dim"]
    return settings
