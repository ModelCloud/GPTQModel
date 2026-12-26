# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Reversible MiniCPM-SALA release/runtime checkpoint naming."""

from __future__ import annotations

from ..runtime import WeightRenaming


_TOP_LEVEL_TO_RUNTIME = (
    ("model.embed_tokens", "model.token_embedding"),
    ("model.norm", "model.final_layernorm"),
)

_LAYER_TO_RUNTIME = (
    ("self_attn.q_proj", "self_attn.q"),
    ("self_attn.k_proj", "self_attn.k"),
    ("self_attn.v_proj", "self_attn.v"),
    ("self_attn.o_proj", "self_attn.out"),
    ("self_attn.o_gate", "self_attn.gate"),
    ("self_attn.z_proj", "self_attn.gate"),
    ("mlp.gate_proj", "mlp.gate"),
    ("mlp.up_proj", "mlp.up"),
    ("mlp.down_proj", "mlp.down"),
)


def _replace_prefix(name, replacements):
    for source, target in replacements:
        if name == source or name.startswith(source + "."):
            return target + name[len(source):]
    return name


def _split_layer(name, prefix):
    if not name.startswith(prefix):
        return None
    remainder = name[len(prefix):]
    index, separator, tail = remainder.partition(".")
    if not separator or not index.isdigit():
        return None
    return index, tail


def checkpoint_key_for_load(name):
    """Translate a released MiniCPM-SALA key to its canonical runtime spelling."""
    mapped = _replace_prefix(name, _TOP_LEVEL_TO_RUNTIME)
    if mapped != name:
        return mapped
    layer = _split_layer(name, "model.layers.")
    if layer is None:
        return name
    index, tail = layer
    return f"model.layers.{index}.{_replace_prefix(tail, _LAYER_TO_RUNTIME)}"


def conversion_map(layer_types=None):
    """Build runtime -> released renames; gate names follow the layer kind."""

    entries = [
        WeightRenaming(
            "^" + runtime.replace(".", r"\.") + r"\.",
            f"{released}.",
        )
        for released, runtime in _TOP_LEVEL_TO_RUNTIME
    ]
    for released, runtime in _LAYER_TO_RUNTIME:
        if runtime == "self_attn.gate":
            continue
        runtime_pattern = runtime.replace(".", r"\.")
        entries.append(
            WeightRenaming(rf"\.{runtime_pattern}\.", f".{released}.")
        )
    if layer_types is None:
        entries.append(WeightRenaming(r"\.self_attn\.gate\.", ".self_attn.o_gate."))
    else:
        for index, layer_type in enumerate(layer_types):
            released = "o_gate" if layer_type == "full_attention" else "z_proj"
            entries.append(
                WeightRenaming(
                    rf"^model\.layers\.{index}\.self_attn\.gate\.",
                    f"model.layers.{index}.self_attn.{released}.",
                )
            )
    return tuple(entries)


HF_CONVERSION_MAP_REVERSED = conversion_map()


__all__ = [
    "HF_CONVERSION_MAP_REVERSED",
    "checkpoint_key_for_load",
    "conversion_map",
]
