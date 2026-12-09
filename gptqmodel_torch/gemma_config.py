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
