# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Equivalent EXAONE 3 owners in Transformers-native and release safetensors."""

from types import SimpleNamespace


_LAYER_OWNERS = (
    ("input_layernorm", "ln_1"),
    ("post_attention_layernorm", "ln_2"),
    ("self_attn.q_proj", "attn.attention.q_proj"),
    ("self_attn.k_proj", "attn.attention.k_proj"),
    ("self_attn.v_proj", "attn.attention.v_proj"),
    ("self_attn.o_proj", "attn.attention.out_proj"),
    ("mlp.gate_proj", "mlp.c_fc_0"),
    ("mlp.up_proj", "mlp.c_fc_1"),
    ("mlp.down_proj", "mlp.c_proj"),
)


def checkpoint_key_mapping(native_to_release, *, bare=False):
    """Match whole tensor owners and preserve their weight/bias suffixes."""
    native_root, original_root = ("", "") if bare else ("model.", "transformer.")
    owners = [("embed_tokens", "wte"), ("norm", "ln_f")]
    owners.extend(("layers.#." + native, "h.#." + released) for native, released in _LAYER_OWNERS)
    rules = {}
    for native, released in owners:
        native, released = native_root + native, original_root + released
        source, target = (native, released) if native_to_release else (released, native)
        pattern = "^" + source.replace(".", r"\.").replace("#", r"(\d+)") + r"\."
        rules[pattern] = target.replace("#", r"\1") + "."
    return rules


NATIVE_CHECKPOINT_ALIASES = tuple(
    SimpleNamespace(source_patterns=[source], target_patterns=[target], operations=[])
    for source, target in checkpoint_key_mapping(native_to_release=False).items()
)
