# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released-to-runtime names for the Phi-3-small checkpoint boundary."""


_RELEASED_TO_RUNTIME = (
    ("model.embed_tokens", "model.token_embedding"),
    (".self_attn.query_key_value", ".self_attn.fused_qkv"),
    (".self_attn.dense", ".self_attn.out"),
    (".mlp.up_proj", ".mlp.fused_gate_up"),
    (".mlp.down_proj", ".mlp.down"),
)
_RUNTIME_TO_RELEASED = tuple((runtime, released) for released, runtime in _RELEASED_TO_RUNTIME)
_UNCHANGED_MARKERS = (
    ".input_layernorm.",
    ".post_attention_layernorm.",
    ".final_layernorm.",
)


def _translate(name: str, table) -> str | None:
    for source, target in table:
        if name == source:
            return target
        if name.startswith(source + "."):
            return target + name[len(source):]
        if source.startswith(".") and source in name:
            return name.replace(source, target)
    if any(marker in name for marker in _UNCHANGED_MARKERS):
        return name
    return None


def runtime_checkpoint_name(released_name: str) -> str | None:
    """Return the canonical runtime name for a released checkpoint key."""
    if "self_attn.rotary_emb.inv_freq" in released_name:
        return None
    return _translate(released_name, _RELEASED_TO_RUNTIME)


def released_checkpoint_name(runtime_name: str) -> str | None:
    """Return the released checkpoint name for a canonical runtime key."""
    return _translate(runtime_name, _RUNTIME_TO_RELEASED)


def phi3small_key_for_load(name: str) -> str:
    """Definition-owned loader alias; unknown keys stay unchanged for diagnostics."""
    return runtime_checkpoint_name(name) or name


def phi3small_key_for_save(name: str) -> str:
    """Definition-owned saver alias; unknown keys stay unchanged for diagnostics."""
    return released_checkpoint_name(name) or name
