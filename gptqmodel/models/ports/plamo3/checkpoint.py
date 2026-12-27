# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released PLaMo 3 checkpoint spellings and their canonical runtime names."""

from __future__ import annotations

from types import SimpleNamespace

from ..runtime import WeightRenaming


conversion_map = {
    "model.embed_tokens": "model.token_embedding",
    "model.norm": "model.final_layernorm",
    "model.layers.layers": "model.layers",
    "mixer.qkv_proj": "self_attn.fused_qkv",
    "mixer.o_proj": "self_attn.out",
    "mixer.q_norm": "self_attn.q_norm",
    "mixer.k_norm": "self_attn.k_norm",
    "pre_mixer_norm": "input_layernorm",
    "post_mixer_norm": "post_attention_layernorm",
    "pre_mlp_norm": "pre_feedforward_layernorm",
    "post_mlp_norm": "post_feedforward_layernorm",
    "mlp.gate_up_proj": "mlp.fused_gate_up",
    "mlp.down_proj": "mlp.down",
}


def _replace_component(name: str, source: str, target: str) -> str:
    if name == source:
        return target
    if name.startswith(source + "."):
        return target + name[len(source):]
    return name


_LAYER_COMPONENTS = (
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


def checkpoint_key_for_load(name: str) -> str:
    """Map a released checkpoint key onto the canonical runtime path.

    Unrelated keys and suffixes (``.weight`` or any other tail) are preserved.
    """

    if not isinstance(name, str):
        return name
    result = name
    for released, runtime in (
        ("model.embed_tokens", "model.token_embedding"),
        ("model.norm", "model.final_layernorm"),
        ("model.layers.layers", "model.layers"),
    ):
        replaced = _replace_component(result, released, runtime)
        if replaced != result:
            result = replaced
            break
    if result.startswith("model.layers."):
        prefix, _, remainder = result.partition("model.layers.")
        index, separator, tail = remainder.partition(".")
        if separator:
            for released, runtime in _LAYER_COMPONENTS:
                replaced = _replace_component(tail, released, runtime)
                if replaced != tail:
                    result = f"{prefix}model.layers.{index}.{replaced}"
                    break
    for released, runtime in _LAYER_COMPONENTS:
        replaced = _replace_component(result, released, runtime)
        if replaced != result:
            result = replaced
            break
    return result


def _entry(runtime_pattern: str, released_pattern: str):
    return SimpleNamespace(
        source_patterns=[runtime_pattern],
        target_patterns=[released_pattern],
        operations=[],
    )


def _literal(text: str) -> str:
    return text.replace(".", r"\.")


def _build_conversion_entries():
    entries = []
    top_level = (
        ("model.token_embedding", "model.embed_tokens"),
        ("model.final_layernorm", "model.norm"),
    )
    for runtime, released in top_level:
        entries.append(
            _entry(
                rf"^{_literal(runtime)}\.(.+)$",
                rf"^{_literal(released)}.\1$",
            )
        )
        entries.append(
            _entry(rf"^{_literal(runtime)}$", rf"^{_literal(released)}$")
        )
    for released, runtime in _LAYER_COMPONENTS:
        runtime_layer = rf"model\.layers\.(\d+)\.{_literal(runtime)}"
        released_layer = rf"model\.layers\.layers.\1.{_literal(released)}"
        entries.append(
            _entry(
                rf"^{runtime_layer}\.(.+)$",
                rf"^{released_layer}.\2$",
            )
        )
        entries.append(_entry(rf"^{runtime_layer}$", rf"^{released_layer}$"))
    return tuple(entries)


HF_CONVERSION_MAP_REVERSED = _build_conversion_entries()


def _build_load_entries():
    """Released -> runtime parameter entries for direct model loading."""

    entries = [
        WeightRenaming(
            r"^model\.embed_tokens\.weight$", "model.token_embedding.weight"
        ),
        WeightRenaming(
            r"^model\.norm\.weight$", "model.final_layernorm.weight"
        ),
    ]
    for released, runtime in _LAYER_COMPONENTS:
        released_path = released.replace(".", r"\.")
        entries.append(
            WeightRenaming(
                rf"^model\.layers\.layers\.(\d+)\.{released_path}\.weight$",
                f"model.layers.\\1.{runtime}.weight",
            )
        )
    return tuple(entries)


LOAD_CONVERSION_MAPPING = _build_load_entries()


__all__ = [
    "HF_CONVERSION_MAP_REVERSED",
    "LOAD_CONVERSION_MAPPING",
    "checkpoint_key_for_load",
    "conversion_map",
]
