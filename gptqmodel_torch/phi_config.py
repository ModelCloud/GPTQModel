# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize Phi-family checkpoint configuration."""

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


def _rotary_head_dim(config):
    head_dim = config.get("head_dim")
    if head_dim is None:
        head_dim = _positive_int(config.get("hidden_size"), "hidden_size") // _positive_int(
            config.get("num_attention_heads"), "num_attention_heads"
        )
    return _positive_int(head_dim, "head_dim")


def phi3_config(config, *, multimodal=False):
    rotary = rotary_parameters(config)
    if not isinstance(rotary, dict):
        raise ValueError("Expected a Phi-3 rotary configuration")
    kind = rotary.get("rope_type", rotary.get("type", "default"))
    kinds = ("default", "longrope", "su", "yarn") if multimodal else ("default", "longrope", "su")
    if kind not in kinds or rotary.get("type", kind) != kind:
        raise ValueError(f"Unsupported Phi-3 rotary type {kind!r}")
    if any(config.get(key) for key in ("attention_bias", "mlp_bias", "vision_config", "num_local_experts")):
        raise ValueError("StandalonePhi3 requires bias-free dense text decoder projections")
    fraction = _positive_float(
        rotary.get("partial_rotary_factor", config.get("partial_rotary_factor", 1)), "partial_rotary_factor",
    )
    head_dim = _rotary_head_dim(config)
    rotary_width = int(fraction * head_dim)
    if fraction > 1 or (fraction != 1 and not multimodal) or rotary_width < 2 or rotary_width % 2:
        raise ValueError("Unexpected Phi-3 rotary width")
    config = config.copy()
    config.setdefault("rms_norm_eps", 1e-5)
    if kind == "default":
        if fraction != 1:
            config["rope_parameters"] = {"rope_theta": rotary.get("rope_theta", config.get("rope_theta", 10000.0))}
            config["partial_rotary_factor"] = 1
        return config, None, rotary_width
    if rotary.keys() - {
        "rope_type", "type", "rope_theta", "partial_rotary_factor", "original_max_position_embeddings",
        "factor", "attention_factor", "short_factor", "long_factor",
    }:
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
        stretch = math.log(max(1, factor))
        scale = 1 + 0.1 * stretch if kind == "yarn" else math.sqrt(1 + stretch / math.log(original_length))
    scale = _positive_float(scale, "attention_factor")
    factors = tuple(frequency_factors(rotary, name, rotary_width) for name in ("short_factor", "long_factor"))
    config["rope_parameters"] = {"rope_theta": rotary.get("rope_theta", config.get("rope_theta", 10000.0))}
    config["partial_rotary_factor"] = 1
    return config, Phi3LongRoPE(original_length, scale, factors), rotary_width


_SPARSEMIXER_DEFAULTS = {
    "num_local_experts": 16, "num_experts_per_tok": 2, "num_key_value_heads": 8,
    "rms_norm_eps": 1e-5, "rope_theta": 1000000.0, "router_jitter_noise": 0.01,
    "hidden_act": "silu", "lm_head_bias": False,
}


def _validate_sparsemixer(config):
    experts = _positive_int(config["num_local_experts"], "num_local_experts")
    top_k = _positive_int(config["num_experts_per_tok"], "num_experts_per_tok")
    if top_k > experts:
        raise ValueError("num_experts_per_tok exceeds num_local_experts")
    jitter = config["router_jitter_noise"]
    if type(jitter) not in (int, float) or not math.isfinite(jitter) or jitter < 0:
        raise ValueError("router_jitter_noise must be a finite nonnegative number")
    return top_k


@dataclass(frozen=True)
class PhiMoeLongRoPE:
    original_length: int
    short_scale: float
    long_scale: float
    short_factor: tuple


def phimoe_config(config):
    config = {
        "hidden_size": 4096,
        "intermediate_size": 6400,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "vocab_size": 32064,
        **_SPARSEMIXER_DEFAULTS,
        **config,
    }
    if config["hidden_act"] not in ("silu", "gelu"):
        raise ValueError("PhiMoE supports SiLU and GELU experts")
    _validate_sparsemixer(config)
    if type(config["lm_head_bias"]) is not bool or config.get("mlp_bias"):
        raise ValueError("Expected a boolean lm_head_bias and bias-free PhiMoE experts")
    params = rotary_parameters(config)
    if not isinstance(params, dict):
        raise ValueError("Expected a PhiMoE rotary configuration")
    kind = params.get("rope_type", params.get("type", "default"))
    if kind not in ("default", "longrope"):
        raise ValueError(f"Unsupported PhiMoE rotary type {kind!r}")
    if config.get("architectures") == ["PhiMoEForCausalLM"]:
        config["architectures"] = ["PhimoeForCausalLM"]
    if params.get("type", kind) != kind:
        raise ValueError("Conflicting PhiMoE rotary types")
    params = {**params, "rope_type": kind}
    params.pop("type", None)
    config.pop("rope_scaling", None)
    config["rope_parameters"] = params
    longrope = None
    settings = config
    if kind == "longrope":
        allowed = {
            "type",
            "rope_type",
            "rope_theta",
            "factor",
            "attention_factor",
            "partial_rotary_factor",
            "original_max_position_embeddings",
            "short_mscale",
            "long_mscale",
            "short_factor",
            "long_factor",
        }
        if params.keys() - allowed:
            raise ValueError("Unexpected PhiMoE LongRoPE parameters")
        settings = {
            **config,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": params.get("rope_theta", config["rope_theta"]),
            },
        }
        if params.get("partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("PhiMoE requires full-head rotary embeddings")
        original_length = _positive_int(
            params.get("original_max_position_embeddings"), "original_max_position_embeddings"
        )
        short_scale = _positive_float(params.get("short_mscale"), "short_mscale")
        long_scale = _positive_float(params.get("long_mscale"), "long_mscale")
        head_dim = _rotary_head_dim(config)
        short = frequency_factors(params, "short_factor", head_dim)
        frequency_factors(params, "long_factor", head_dim)
        longrope = PhiMoeLongRoPE(original_length, short_scale, long_scale, short)
    return settings, config, longrope


def grinmoe_config(config):
    config = {**_SPARSEMIXER_DEFAULTS, **config}
    if config.get("architectures") == ["GRIN-MoE"]:
        config["architectures"] = ["GRINMoEForCausalLM"]
    if _validate_sparsemixer(config) != 2:
        raise ValueError("GRIN-MoE requires top-2 routing and at least two experts")
    if type(config["lm_head_bias"]) is not bool or config.get("mlp_bias"):
        raise ValueError("Expected a boolean lm_head_bias and bias-free GRIN-MoE experts")
    if config.get("rope_scaling") or config.get("rope_parameters"):
        raise ValueError("GRIN-MoE uses unscaled rotary embeddings with rope_theta")
    window = config.get("sliding_window")
    if window is not None and (type(window) is not int or window < 0):
        raise ValueError("sliding_window must be a nonnegative integer")
    count = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
    if config.get("layer_types") not in (None, ["full_attention"] * count):
        raise ValueError("GRIN-MoE requires a uniform attention schedule")
    # The published eager route counts preceding keys. The shared cache
    # counts the query itself in its retained window.
    return {
        **config, "layer_types": None, "sliding_window": None if window is None else window + 1,
    }, config
