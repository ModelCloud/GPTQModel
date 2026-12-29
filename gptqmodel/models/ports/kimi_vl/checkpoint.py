# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Boundary translation between released Kimi-VL names and canonical runtime names."""

from __future__ import annotations

import pcre


_DERIVED_ROPE = pcre.compile(
    r"^language_model\.model\.layers\.(\d+)\.self_attn\.rotary_emb\.inv_freq$"
)


def is_derived_rope_key(name: str) -> bool:
    """Whether ``name`` is the published, non-persistent rotary frequency buffer."""
    return _DERIVED_ROPE.search(name) is not None


_LOAD_TEXT_RULES = (
    (pcre.compile(r"^language_model\.model\.embed_tokens\."), "language_model.model.token_embedding."),
    (pcre.compile(r"\.self_attn\.q_proj\."), ".self_attn.q."),
    (pcre.compile(r"\.self_attn\.o_proj\."), ".self_attn.out."),
    (pcre.compile(r"\.self_attn\.kv_a_proj_with_mqa\."), ".self_attn.wkv_a."),
    (pcre.compile(r"\.self_attn\.kv_b_proj\."), ".self_attn.wkv_b."),
    (pcre.compile(r"\.mlp\.gate\.e_score_correction_bias$"), ".mlp.router.e_score_correction_bias"),
    (pcre.compile(r"\.(gate|up|down)_proj\."), r".\1."),
)
_SAVE_PROJECTION = pcre.compile(r"\.(gate|up|down)\.")
_MOE_ROUTER = pcre.compile(
    r"^language_model\.model\.layers\.(\d+)\.mlp\.gate\.weight$"
)


def _is_moe_router_weight(name: str) -> bool:
    match = _MOE_ROUTER.search(name)
    if match is None:
        return False
    return int(match.group(1)) >= 1


def _apply_rules(name: str, rules) -> str:
    for pattern, replacement in rules:
        name = pattern.sub(replacement, name, count=1)
    return name


def checkpoint_key_for_load(name: str) -> str:
    """Translate a released checkpoint key to its canonical runtime key."""
    if is_derived_rope_key(name):
        return name
    if name.startswith("language_model."):
        name = name.replace(".post_attention_layernorm.", ".post_attn_layernorm.", 1)
        name = _apply_rules(name, _LOAD_TEXT_RULES)
        if _is_moe_router_weight(name):
            return name.replace(".mlp.gate.weight", ".mlp.router.weight", 1)
        return name
    if name.startswith("multi_modal_projector."):
        return "modality_projector." + name.removeprefix("multi_modal_projector.")
    if name.startswith("vision_tower."):
        return (
            name.replace("vision_tower.patch_embed.proj.", "vision_tower.patch_embedding.proj.")
            .replace("vision_tower.patch_embed.pos_emb.", "vision_tower.position_embedding.")
            .replace("vision_tower.encoder.blocks.", "vision_tower.encoder.layers.")
            .replace(".norm0.", ".input_layernorm.")
            .replace(".norm1.", ".post_attn_layernorm.")
            .replace(".wqkv.", ".self_attn.fused_qkv.")
            .replace(".wo.", ".self_attn.out.")
            .replace(".mlp.fc0.", ".mlp.up.")
            .replace(".mlp.fc1.", ".mlp.down.")
        )
    return name


def checkpoint_key_for_save(name: str) -> str:
    """Translate a canonical runtime key back to the released checkpoint spelling."""
    if name.startswith("language_model.model.token_embedding."):
        name = name.replace(
            "language_model.model.token_embedding.",
            "language_model.model.embed_tokens.",
            1,
        )
    if name.startswith("language_model."):
        name = name.replace(".post_attn_layernorm.", ".post_attention_layernorm.", 1)
        name = name.replace(".self_attn.q.", ".self_attn.q_proj.", 1)
        name = name.replace(".self_attn.out.", ".self_attn.o_proj.", 1)
        name = name.replace(".self_attn.wkv_a.", ".self_attn.kv_a_proj_with_mqa.", 1)
        name = name.replace(".self_attn.wkv_b.", ".self_attn.kv_b_proj.", 1)
        name = _SAVE_PROJECTION.sub(r".\1_proj.", name, count=1)
        if name.endswith(".mlp.router.weight"):
            name = name.removesuffix(".mlp.router.weight") + ".mlp.gate.weight"
        elif name.endswith(".mlp.router.e_score_correction_bias"):
            name = (
                name.removesuffix(".mlp.router.e_score_correction_bias")
                + ".mlp.gate.e_score_correction_bias"
            )
        return name
    if name.startswith("modality_projector."):
        return "multi_modal_projector." + name.removeprefix("modality_projector.")
    if name.startswith("vision_tower."):
        name = name.replace(
            "vision_tower.patch_embedding.proj.",
            "vision_tower.patch_embed.proj.",
            1,
        )
        name = name.replace(
            "vision_tower.position_embedding.",
            "vision_tower.patch_embed.pos_emb.",
            1,
        )
        name = name.replace(
            "vision_tower.encoder.layers.",
            "vision_tower.encoder.blocks.",
            1,
        )
        name = name.replace(".input_layernorm.", ".norm0.", 1)
        name = name.replace(".post_attn_layernorm.", ".norm1.", 1)
        name = name.replace(".self_attn.fused_qkv.", ".wqkv.", 1)
        name = name.replace(".self_attn.out.", ".wo.", 1)
        name = name.replace(".mlp.up.", ".mlp.fc0.", 1)
        name = name.replace(".mlp.down.", ".mlp.fc1.", 1)
        return name
    return name


__all__ = [
    "checkpoint_key_for_load",
    "checkpoint_key_for_save",
    "is_derived_rope_key",
]
