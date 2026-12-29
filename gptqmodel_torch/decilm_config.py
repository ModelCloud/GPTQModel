# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve DeciLM and Nemotron-NAS checkpoint block layouts before construction."""

import math

from .model_config import _positive_int


def _attention(part, heads):
    # Nested NAS checkpoint fields retain their published names.
    if "num_sink_tokens" in part:
        part["sink_tokens"] = part.pop("num_sink_tokens")
    part = {
        "window_length": None, "sink_tokens": None, "unshifted_sink": False,
        "use_prefill_window_in_sink_attention": False, **part,
    }
    repeat = _positive_int(part.get("n_heads_in_group"), "n_heads_in_group")
    if heads % repeat:
        raise ValueError("n_heads_in_group must divide num_attention_heads")
    part["key_value_heads"] = heads // repeat
    window, sinks, unshifted = part["window_length"], part["sink_tokens"], part["unshifted_sink"]
    if window is not None and (
        type(window) is not int or window < 0 or window == 0 and not unshifted
    ):
        raise ValueError("Invalid NAS attention window_length")
    if sinks is not None and (
        window is None
        or type(sinks) is not int
        or sinks < 0
        or not unshifted
        and not 0 < sinks < window
    ):
        raise ValueError("Invalid NAS sink count for attention window")
    if unshifted and part["use_prefill_window_in_sink_attention"]:
        raise ValueError("Unshifted sinks cannot use a prefill window")
    return part


def nas_config(config):
    blocks = config.get("block_configs")
    if (
        not isinstance(blocks, list)
        or len(blocks) != config["layers_hidden"]
        or any(
            not isinstance(block, dict)
            or not all(isinstance(block.get(name), dict) for name in ("attention", "ffn"))
            for block in blocks
        )
    ):
        raise ValueError("NAS block_configs must declare attention and ffn for every layer")
    normalized = []
    for block in blocks:
        attn, ffn = ({"no_op": False, "replace_with_linear": False, **block[key]} for key in ("attention", "ffn"))
        for part in (attn, ffn):
            if part["no_op"] and part["replace_with_linear"]:
                raise ValueError("A NAS subblock cannot be both no_op and linear")
        if not attn["no_op"] and not attn["replace_with_linear"]:
            attn = _attention(attn, config["attention_heads"])
        if not ffn["no_op"] and not ffn["replace_with_linear"]:
            mult = ffn.get("ffn_mult")
            if type(mult) not in (float, int) or not math.isfinite(mult) or mult <= 0:
                raise ValueError("An active NAS FFN requires a positive ffn_mult")
            raw = int(2 * round(mult, 6) * config["hidden_size"] / 3)
            ffn["intermediate_size"] = ffn.get("intermediate_size") or ((raw + 255) // 256) * 256
        normalized.append({**block, "attention": attn, "ffn": ffn})
    return {
        "rms_norm_eps": 1e-6, **config, "sliding_window": None, "intermediate_size": config["hidden_size"],
        "key_value_heads": config["attention_heads"], "block_configs": normalized,
    }


def decilm_config(config):
    config = dict(config)
    if config.get("block_configs") is not None:
        raise ValueError(
            "The dense DeciLM route requires num_key_value_heads_per_layer, without NAS block_configs"
        )
    if config.get("sliding_window") is not None:
        raise ValueError("Dense DeciLM requires full causal attention")
    heads = _positive_int(config.get("attention_heads", 32), "attention_heads")
    count = _positive_int(config.get("layers_hidden", 32), "layers_hidden")
    config.setdefault("attention_heads", heads)
    config.setdefault("layers_hidden", count)
    config.setdefault("hidden_size", 4096)
    config.setdefault("intermediate_size", 11008)
    config.setdefault("vocab", 32000)
    if config.get("key_value_heads_per_layer") is None:
        kv_heads = config.get("key_value_heads")
        config["key_value_heads_per_layer"] = [heads if kv_heads is None else kv_heads] * count
    schedule = config["key_value_heads_per_layer"]
    if (
        not isinstance(schedule, list)
        or len(schedule) != count
        or any(type(kv) is not int or kv <= 0 or heads % kv for kv in schedule)
    ):
        raise ValueError("num_key_value_heads_per_layer must contain one positive divisor per decoder layer")
    if config.get("head_dim", config["hidden_size"] // heads) * heads != config["hidden_size"]:
        raise ValueError("DeciLM requires hidden_size to equal head_dim times num_attention_heads")
    return config
