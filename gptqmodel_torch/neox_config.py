# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint options for GPT-NeoX and decoders using its layers."""

from .model_config import _partial_rotary_width, _positive_float, _positive_int, rotary_parameters


def neox_config(config, family, architecture):
    config = {
        "attention_bias": True, "use_parallel_residual": True, "hidden_act": "gelu",
        "layer_norm_eps": 1e-5, **config,
    }
    if config.get("model_type") != family or config.get("architectures") not in (
        None,
        [],
        [architecture],
    ):
        raise ValueError(f"Expected a {architecture} checkpoint")
    for name in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "vocab_size"):
        _positive_int(config.get(name), name)
    for name in ("use_parallel_residual", "attention_bias", "tie_word_embeddings"):
        if name in config and type(config[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    if config["hidden_act"] not in ("gelu", "relu", "silu"):
        raise ValueError(f"Unsupported GPT-NeoX hidden_act {config['hidden_act']!r}")
    if config.get("is_encoder_decoder") or config.get("add_cross_attention"):
        raise ValueError("GPT-NeoX requires a decoder-only checkpoint")
    _positive_float(config["layer_norm_eps"], "layer_norm_eps")
    width, heads = config["hidden_size"], config["num_attention_heads"]
    if width % heads:
        raise ValueError("hidden_size must be divisible by num_attention_heads")
    rotary = rotary_parameters(config)
    if not isinstance(rotary, dict) or rotary.get("rope_type", rotary.get("type", "default")) != "default":
        raise ValueError("Standalone GPT-NeoX supports default rotary embeddings")
    fraction = _positive_float(rotary.get("partial_rotary_factor", config.get("rotary_pct", 0.25)), "rotary_pct")
    head_width = width // heads
    rotary_width = int(head_width * fraction)
    if fraction > 1 or 2 * ((rotary_width + 1) // 2) > head_width:
        raise ValueError("The configured rotary width must fit in one attention head")
    rope = {
        "type": "default",
        "theta": _positive_float(rotary.get("rope_theta", config.get("rotary_emb_base", 10000)), "rope_theta"),
    }
    return config, rotary_width, rope


def phi_config(config, family, architecture, defaults, activations):
    if config.get("model_type") != family or config.get("architectures") not in (
        None,
        [],
        [architecture],
    ):
        raise ValueError(f"Expected a {architecture} checkpoint")
    config = {"qk_layernorm": False, "use_parallel_residual": True, "layer_norm_eps": 1e-5, **defaults, **config, "attention_bias": True}
    if config.get("is_encoder_decoder") or config.get("add_cross_attention"):
        raise ValueError(f"{family} requires a decoder-only checkpoint")
    for name in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "vocab_size"):
        _positive_int(config[name], name)
    for name in ("qk_layernorm", "tie_word_embeddings"):
        if name in config and type(config[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    if config["hidden_act"] not in activations:
        raise ValueError(f"Unsupported {family} activation {config['hidden_act']!r}")
    width, heads = config["hidden_size"], config["num_attention_heads"]
    kv_heads = config.get("num_key_value_heads")
    kv_heads = heads if kv_heads is None else _positive_int(kv_heads, "num_key_value_heads")
    if heads % kv_heads or ("head_dim" not in config and width % heads):
        raise ValueError(f"Invalid {family} attention head dimensions")
    head_dim = _positive_int(config.get("head_dim", width // heads), "head_dim")
    rope = rotary_parameters(config)
    if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type", "default")) != "default":
        raise ValueError(f"Standalone {family} supports default rotary embeddings")
    rotary_width = _partial_rotary_width(config, head_dim, 0.5)
    theta = _positive_float(rope.get("rope_theta", config.get("rope_theta", 10000)), "rope_theta")
    rope = {"type": "default", "theta": theta}
    config["num_key_value_heads"] = kv_heads
    config["head_dim"] = head_dim
    return config, rotary_width, rope


def neox_japanese_config(config):
    width = _positive_int(config.get("hidden_size", 2560), "hidden_size")
    multiple = _positive_int(config.get("intermediate_multiple_size", 4), "intermediate_multiple_size")
    return {
        "hidden_size": width, "num_hidden_layers": 32, "num_attention_heads": 32, "vocab_size": 32000,
        "tie_word_embeddings": True, "attention_bias": False, "rotary_pct": 1.0, **config,
        "intermediate_size": width * multiple, "use_parallel_residual": False,
    }
