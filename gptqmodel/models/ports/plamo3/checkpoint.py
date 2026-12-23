# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released PLaMo 3 checkpoint spelling and runtime canonical vocabulary."""

from types import SimpleNamespace


_TOP_LEVEL_TO_RUNTIME = (
    ("model.embed_tokens", "model.token_embedding"),
    ("model.norm", "model.final_layernorm"),
)
_TOP_LEVEL_TO_CHECKPOINT = tuple((runtime, released) for released, runtime in _TOP_LEVEL_TO_RUNTIME)

_LAYER_TO_RUNTIME = (
    ("mixer.qkv_proj", "self_attn.fused_qkv"),
    ("mixer.o_proj", "self_attn.out"),
    ("mixer.q_norm", "self_attn.q_norm"),
    ("mixer.k_norm", "self_attn.k_norm"),
    ("pre_mixer_norm", "input_layernorm"),
    ("post_mixer_norm", "post_attention_layernorm"),
    ("pre_mlp_norm", "pre_feedforward_layernorm"),
    ("post_mlp_norm", "post_feedforward_layernorm"),
    ("mlp.gate_up_proj", "mlp.fused_gate_up"),
    ("mlp.down_proj", "mlp.down"),
)
_LAYER_TO_CHECKPOINT = tuple((runtime, released) for released, runtime in _LAYER_TO_RUNTIME)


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
    """Translate a released checkpoint key to the canonical runtime spelling."""
    mapped = _replace_prefix(name, _TOP_LEVEL_TO_RUNTIME)
    if mapped != name:
        return mapped
    layer = _split_layer(name, "model.layers.layers.")
    if layer is None:
        return name
    index, tail = layer
    tail = _replace_prefix(tail, _LAYER_TO_RUNTIME)
    return f"model.layers.{index}.{tail}"


def checkpoint_key_for_save(name):
    """Translate a canonical runtime key back to the released checkpoint spelling."""
    mapped = _replace_prefix(name, _TOP_LEVEL_TO_CHECKPOINT)
    if mapped != name:
        return mapped
    layer = _split_layer(name, "model.layers.")
    if layer is None:
        return name
    index, tail = layer
    tail = _replace_prefix(tail, _LAYER_TO_CHECKPOINT)
    return f"model.layers.layers.{index}.{tail}"


def _top_level_entry(runtime_prefix, released_prefix):
    escaped = runtime_prefix.replace(".", r"\.")
    return SimpleNamespace(
        source_patterns=[rf"^{escaped}(.+)$"],
        target_patterns=["^" + released_prefix + r"\1$"],
        operations=[],
    )


def _layer_entry(runtime_suffix, released_suffix):
    escaped = runtime_suffix.replace(".", r"\.")
    return SimpleNamespace(
        source_patterns=[rf"^model\.layers\.(\d+)\.{escaped}\.(.+)$"],
        target_patterns=["^model.layers.layers." + r"\1." + released_suffix + r".\2"],
        operations=[],
    )


def conversion_map():
    entries = [
        _top_level_entry(runtime, released)
        for released, runtime in _TOP_LEVEL_TO_RUNTIME
    ]
    entries.extend(
        _layer_entry(runtime, released)
        for runtime, released in _LAYER_TO_CHECKPOINT
    )
    return tuple(entries)


HF_CONVERSION_MAP_REVERSED = conversion_map()


__all__ = [
    "HF_CONVERSION_MAP_REVERSED",
    "checkpoint_key_for_load",
    "checkpoint_key_for_save",
    "conversion_map",
]
