# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint key translation for Intern-S2-Mobius."""

import pcre


_EMBED_TOKENS = pcre.compile(r"(^|\.)embed_tokens(?=\.|$)")
_SHARED_EXPERT = pcre.compile(
    r"(\.mlp\.shared_expert\.)(gate_proj|up_proj|down_proj)(?=\.|$)"
)
_SHARED_EXPERT_MAP = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
_TEXT_ATTN = pcre.compile(r"(\.self_attn\.)(q_proj|k_proj|v_proj|o_proj)(?=\.|$)")
_TEXT_ATTN_MAP = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "out"}
_META_ROUTER = pcre.compile(r"(\.meta_mlp\.\d+\.)gate\.weight$")
_EXPERTS_DOWN = pcre.compile(r"(\.experts\.)down_proj(?=\.|$)")
_VISION_ATTN = pcre.compile(
    r"(\.visual\.blocks\.\d+\.)(?:attn\.)(qkv|proj)(?=\.|$)"
)
_VISION_ATTN_MAP = {"qkv": "self_attn.fused_qkv", "proj": "self_attn.out"}
_VISION_NORM = pcre.compile(r"(\.visual\.blocks\.\d+\.)(norm1|norm2)(?=\.|$)")
_VISION_NORM_MAP = {"norm1": "input_layernorm", "norm2": "post_attn_layernorm"}


def checkpoint_key_for_load(name: str) -> str:
    """Translate released Intern-S2-Mobius tensor paths into canonical runtime paths."""
    if name.startswith("model.visual."):
        name = name.replace("model.visual.patch_embed.", "model.visual.patch_embedding.")
        name = name.replace("model.visual.pos_embed.", "model.visual.position_embedding.")
        name = _VISION_ATTN.sub(
            lambda match: match.group(1) + _VISION_ATTN_MAP[match.group(2)],
            name,
        )
        name = _VISION_NORM.sub(
            lambda match: match.group(1) + _VISION_NORM_MAP[match.group(2)],
            name,
        )
        return name

    name = name.replace(".post_attention_layernorm.", ".post_attn_layernorm.")
    name = _EMBED_TOKENS.sub(r"\1token_embedding", name)
    name = _SHARED_EXPERT.sub(
        lambda match: match.group(1) + _SHARED_EXPERT_MAP[match.group(2)],
        name,
    )
    name = _TEXT_ATTN.sub(
        lambda match: match.group(1) + _TEXT_ATTN_MAP[match.group(2)],
        name,
    )
    name = _META_ROUTER.sub(r"\1router.weight", name)
    name = _EXPERTS_DOWN.sub(r"\1down", name)
    return name


__all__ = ["checkpoint_key_for_load"]
