# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Phi checkpoint rotary configuration."""

import math
from dataclasses import dataclass

from .model_config import _positive_float, _positive_int, rotary_parameters


@dataclass(frozen=True)
class Phi3LongRoPE:
    original_length: int
    scale: float
    factors: tuple


def frequency_factors(params, name, head_dim):
    factors = params.get(name)
    if not isinstance(factors, (tuple, list)) or len(factors) != head_dim // 2:
        raise ValueError(f"{name} requires one value per rotary frequency")
    return tuple(_positive_float(value, name) for value in factors)


def phi3_config(config):
    rotary = rotary_parameters(config)
    if not isinstance(rotary, dict):
        raise ValueError("Expected a Phi-3 rotary configuration")
    kind = rotary.get("rope_type", rotary.get("type", "default"))
    if kind not in ("default", "longrope", "su") or rotary.get("type", kind) != kind:
        raise ValueError(f"Unsupported Phi-3 rotary type {kind!r}")
    if any(config.get(key) for key in ("attention_bias", "mlp_bias", "vision_config", "num_local_experts")):
        raise ValueError("StandalonePhi3 requires bias-free dense text decoder projections")
    config = config.copy()
    config.setdefault("rms_norm_eps", 1e-5)
    if kind == "default":
        return config, None
    if rotary.keys() - {
        "rope_type", "type", "rope_theta", "partial_rotary_factor", "original_max_position_embeddings",
        "factor", "attention_factor", "short_factor", "long_factor",
    } or rotary.get("partial_rotary_factor", config.get("partial_rotary_factor", 1)) != 1:
        raise ValueError("Unexpected Phi-3 LongRoPE parameters")
    original_length = _positive_int(
        rotary.get("original_max_position_embeddings", config.get("original_max_position_embeddings")),
        "original_max_position_embeddings",
    )
    maximum = _positive_int(config.get("max_position_embeddings"), "max_position_embeddings")
    if not 1 < original_length < maximum:
        raise ValueError("Phi-3 LongRoPE requires an original context between one and max_position_embeddings")
    factor = rotary.get("factor")
    factor = maximum / original_length if factor is None else _positive_float(factor, "factor")
    scale = rotary.get("attention_factor")
    if scale is None:
        scale = math.sqrt(1 + math.log(max(1, factor)) / math.log(original_length))
    scale = _positive_float(scale, "attention_factor")
    head_dim = config.get("head_dim")
    if head_dim is None:
        head_dim = _positive_int(config.get("hidden_size"), "hidden_size") // _positive_int(
            config.get("num_attention_heads"), "num_attention_heads"
        )
    factors = tuple(frequency_factors(rotary, name, head_dim) for name in ("short_factor", "long_factor"))
    config["rope_parameters"] = {"rope_theta": rotary.get("rope_theta", config.get("rope_theta", 10000.0))}
    return config, Phi3LongRoPE(original_length, scale, factors)
