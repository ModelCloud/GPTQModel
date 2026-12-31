# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released Phi-3-small checkpoint spelling and runtime canonical vocabulary."""

from types import SimpleNamespace


_TOP_LEVEL = (
    ("model.embed_tokens", "model.token_embedding"),
)

_LAYER = (
    ("post_attention_layernorm", "post_attn_layernorm"),
    ("self_attn.query_key_value", "self_attn.fused_qkv"),
    ("self_attn.dense", "self_attn.out"),
    ("mlp.up_proj", "mlp.fused_gate_up"),
    ("mlp.down_proj", "mlp.down"),
)


def _replace_prefix(name, replacements):
    for source, target in replacements:
        if name == source or name.startswith(source + "."):
            return target + name[len(source):]
    return None


def _split_layer(name):
    prefix = "model.layers."
    if not name.startswith(prefix):
        return None
    remainder = name[len(prefix):]
    index, separator, tail = remainder.partition(".")
    if not separator or not index.isdigit():
        return None
    return index, tail


def _unchanged_name(name):
    if name == "model.final_layernorm" or name.startswith("model.final_layernorm."):
        return name
    layer = _split_layer(name)
    if layer is None:
        return None
    _, tail = layer
    if tail == "input_layernorm" or tail.startswith("input_layernorm."):
        return name
    return None


def runtime_checkpoint_name(name):
    """Translate a released checkpoint key to its canonical runtime name."""

    unchanged = _unchanged_name(name)
    if unchanged is not None:
        return unchanged
    top = _replace_prefix(name, _TOP_LEVEL)
    if top is not None:
        return top
    layer = _split_layer(name)
    if layer is None:
        return None
    index, tail = layer
    if tail == "post_attn_layernorm" or tail.startswith("post_attn_layernorm."):
        return name
    mapped = _replace_prefix(tail, _LAYER)
    if mapped is None:
        return None
    return f"model.layers.{index}.{mapped}"


def released_checkpoint_name(name):
    """Translate a canonical runtime key back to its released spelling."""

    unchanged = _unchanged_name(name)
    if unchanged is not None:
        return unchanged
    top = _replace_prefix(name, tuple((runtime, released) for released, runtime in _TOP_LEVEL))
    if top is not None:
        return top
    layer = _split_layer(name)
    if layer is None:
        return None
    index, tail = layer
    mapped = _replace_prefix(tail, tuple((runtime, released) for released, runtime in _LAYER))
    if mapped is None:
        return None
    return f"model.layers.{index}.{mapped}"


def phi3small_key_for_load(name):
    """Map a released key and leave unknown names visible to the loader."""

    mapped = runtime_checkpoint_name(name)
    return name if mapped is None else mapped


def phi3small_key_for_save(name):
    mapped = released_checkpoint_name(name)
    return name if mapped is None else mapped


def _top_level_entry(runtime_prefix, released_prefix):
    escaped_runtime = runtime_prefix.replace(".", r"\.")
    escaped_released = released_prefix.replace(".", r"\.")
    return SimpleNamespace(
        source_patterns=[rf"^{escaped_runtime}(.+)$"],
        target_patterns=[rf"^{escaped_released}\1$"],
        operations=[],
    )


def _layer_entry(runtime_suffix, released_suffix):
    escaped_runtime = runtime_suffix.replace(".", r"\.")
    escaped_released = released_suffix.replace(".", r"\.")
    return SimpleNamespace(
        source_patterns=[rf"^model\.layers\.(\d+)\.{escaped_runtime}\.(.+)$"],
        target_patterns=[rf"^model\.layers\.\1\.{escaped_released}\.\2$"],
        operations=[],
    )


def conversion_map():
    entries = [
        _top_level_entry(runtime, released)
        for released, runtime in _TOP_LEVEL
    ]
    entries.extend(
        _layer_entry(runtime, released)
        for released, runtime in _LAYER
    )
    return tuple(entries)


CHECKPOINT_MAP = conversion_map()


__all__ = [
    "CHECKPOINT_MAP",
    "conversion_map",
    "phi3small_key_for_load",
    "phi3small_key_for_save",
    "released_checkpoint_name",
    "runtime_checkpoint_name",
]
