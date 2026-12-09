# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint normalization for Gemma decoders."""

from .model_config import _positive_float, _positive_int


def gemma3_rotary_config(config):
    nested = config.get("rope_parameters") or {}
    if not isinstance(nested, dict) or nested.keys() - {"full_attention", "sliding_attention"}:
        raise ValueError("Expected Gemma 3 per-layer-type rope_parameters")
    tables = {}
    for kind in set(config["layer_types"]):
        full = kind == "full_attention"
        settings = dict(nested.get(kind) or {})
        if full and config.get("rope_scaling"):
            settings.update(config["rope_scaling"])
        scaling = settings.get("rope_type", settings.get("type", "default"))
        if scaling not in ("default", "linear") or settings.get("partial_rotary_factor", 1) != 1:
            raise ValueError("Gemma 3 requires full-head default or linear rotary scaling")
        if settings.keys() - {"type", "rope_type", "rope_theta", "factor", "partial_rotary_factor"}:
            raise ValueError("Unrecognized Gemma 3 rotary parameters")
        fallback = config.get("rope_theta", 1e6) if full else config.get("rope_local_base_freq", 1e4)
        theta = _positive_float(settings.get("rope_theta", fallback), "rope_theta")
        factor = _positive_float(settings.get("factor"), "factor") if scaling == "linear" else 1.0
        tables[kind] = (theta, factor)
    return tables


def gemma3_text_config(config):
    config = config.copy()
    config.setdefault("attn_logit_softcapping", None)
    config.setdefault("final_logit_softcapping", None)
    if config.get("layer_types") is None:
        pattern = _positive_int(config.get("sliding_window_pattern", 6), "sliding_window_pattern")
        layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        config["layer_types"] = [
            "full_attention" if (i + 1) % pattern == 0 else "sliding_attention" for i in range(layers)
        ]
    return config


def gemma3n_text_config(config):
    cfg = {
        "vocab_size": 262400,
        "hidden_size": 2048,
        "intermediate_size": 16384,
        "num_hidden_layers": 35,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hidden_activation": "gelu_pytorch_tanh",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "hidden_size_per_layer_input": 256,
        "vocab_size_per_layer_input": 262144,
        "altup_num_inputs": 4,
        "altup_active_idx": 0,
        "altup_correct_scale": True,
        "altup_coef_clip": 120.0,
        "num_kv_shared_layers": 15,
        "laurel_rank": 64,
        "final_logit_softcapping": 30.0,
        **config,
    }
    n = cfg["num_hidden_layers"]
    if not cfg.get("layer_types"):
        cfg["layer_types"] = ["full_attention" if (i + 1) % 5 == 0 else "sliding_attention" for i in range(n)]
    mid = cfg["intermediate_size"]
    if isinstance(mid, int):
        cfg["intermediate_size"] = [mid] * n
    if cfg.get("activation_sparsity_pattern") is None:
        cfg["activation_sparsity_pattern"] = [0.95 if n > 10 and i < 10 else 0.0 for i in range(n)]
    if len(cfg["intermediate_size"]) != n or len(cfg["activation_sparsity_pattern"]) != n:
        raise ValueError("Gemma 3n requires MLP width and sparsity for each layer")
    cfg["global_head_dim"] = cfg["head_dim"]
    if not cfg.get("rope_parameters"):
        cfg["rope_parameters"] = {
            kind: {"rope_type": "default", "rope_theta": cfg.get(key, default)}
            for kind, key, default in [
                ("sliding_attention", "rope_local_base_freq", 10000.0),
                ("full_attention", "rope_theta", 1000000.0),
            ]
        }
    return cfg


def gemma_decoder_config(config, family):
    config = config.copy()
    title = {"gemma3_text": "Gemma3", "vaultgemma": "VaultGemma"}.get(family, family.capitalize())
    if config.get("model_type") != family or config.get("architectures") not in (
        None,
        [],
        [title + "ForCausalLM"],
    ):
        raise ValueError(f"Expected {title} dense causal LM checkpoint")
    if any(
        config.get(key)
        for key in ("use_bidirectional_attention", "mlp_bias", "is_encoder_decoder", "vision_config")
    ):
        raise ValueError(f"Unsupported {title} causal decoder configuration")
    _positive_int(config.get("hidden_size"), "hidden_size")
    layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
    heads = _positive_int(config.get("num_attention_heads"), "num_attention_heads")
    kv = _positive_int(
        config.get("num_key_value_heads", 16 if family == "gemma" else 4), "num_key_value_heads"
    )
    head_dim = _positive_int(config.get("head_dim", 256), "head_dim")
    _positive_int(config.get("vocab_size"), "vocab_size")
    _positive_int(config.get("intermediate_size"), "intermediate_size")
    config["rms_norm_eps"] = _positive_float(config.get("rms_norm_eps", 1e-6), "rms_norm_eps")
    if heads % kv or head_dim % 2:
        raise ValueError("Invalid Gemma query/KV head configuration")
    config["head_dim"] = head_dim
    config["num_key_value_heads"] = kv
    config.setdefault("tie_word_embeddings", True)
    if family != "gemma":
        config.setdefault("query_pre_attn_scalar", 256)
        config.setdefault("attn_logit_softcapping", 50.0)
        config.setdefault("final_logit_softcapping", 30.0)
        _positive_float(config["query_pre_attn_scalar"], "query_pre_attn_scalar")
        for key in ("attn_logit_softcapping", "final_logit_softcapping"):
            if config[key] is not None:
                _positive_float(config[key], key)
        schedule = config.get("layer_types")
        if schedule is None:
            schedule = ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(layers)]
        if (
            not isinstance(schedule, (list, tuple))
            or len(schedule) != layers
            or any(v not in ("sliding_attention", "full_attention") for v in schedule)
        ):
            raise ValueError("Invalid Gemma 2 layer_types")
        window = config.get("sliding_window", 4096)
        if "sliding_attention" in schedule:
            _positive_int(window, "sliding_window")
        config["layer_types"] = schedule
        config["sliding_window"] = window
        windows = tuple(window if kind == "sliding_attention" else None for kind in schedule)
    else:
        config.setdefault("query_pre_attn_scalar", head_dim)
        config.setdefault("attn_logit_softcapping", None)
        config.setdefault("final_logit_softcapping", None)
        windows = (None,) * layers
    config["hidden_activation"] = gemma_mlp_activation(config)
    return config, windows


def gemma_mlp_activation(config):
    if config["model_type"] == "gemma":
        activation = config.get("hidden_act", "gelu_pytorch_tanh")
        if activation == "gelu":
            activation = "gelu_pytorch_tanh"
    else:
        activation = config.get("hidden_activation", "gelu_pytorch_tanh")
    if activation not in ("gelu", "gelu_pytorch_tanh", "silu"):
        raise ValueError(f"Unsupported Gemma activation {activation!r}")
    return activation
