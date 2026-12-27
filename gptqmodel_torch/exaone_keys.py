# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Equivalent EXAONE 3 owners in native safetensors and the runtime model."""

_LAYER_OWNERS = (
    ("input_layernorm", "input_layernorm"),
    ("post_attention_layernorm", "post_attention_layernorm"),
    ("self_attn.q_proj", "self_attn.attention.q"),
    ("self_attn.k_proj", "self_attn.attention.k"),
    ("self_attn.v_proj", "self_attn.attention.v"),
    ("self_attn.o_proj", "self_attn.attention.out"),
    ("mlp.gate_proj", "mlp.gate"),
    ("mlp.up_proj", "mlp.up"),
    ("mlp.down_proj", "mlp.down"),
)


def checkpoint_key_mapping(to_runtime, *, bare=False):
    """Match whole tensor owners and preserve their weight/bias suffixes."""
    native_root, runtime_root = ("", "") if bare else ("model.", "transformer.")
    owners = [("embed_tokens", "token_embedding"), ("norm", "final_layernorm")]
    owners.extend(("layers.#." + native, "h.#." + runtime) for native, runtime in _LAYER_OWNERS)
    rules = {}
    for native, runtime in owners:
        native, runtime = native_root + native, runtime_root + runtime
        source, target = (native, runtime) if to_runtime else (runtime, native)
        pattern = "^" + source.replace(".", r"\.").replace("#", r"(\d+)") + r"\."
        rules[pattern] = target.replace("#", r"\1") + "."
    return rules
