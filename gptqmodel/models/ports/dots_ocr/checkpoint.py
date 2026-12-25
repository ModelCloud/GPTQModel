# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released dots.ocr checkpoint spellings and canonical runtime names."""

from __future__ import annotations


_DECODER_PROJECTION_LOAD = {
    "self_attn.q_proj.": "self_attn.q.",
    "self_attn.k_proj.": "self_attn.k.",
    "self_attn.v_proj.": "self_attn.v.",
    "self_attn.o_proj.": "self_attn.out.",
    "mlp.gate_proj.": "mlp.gate.",
    "mlp.up_proj.": "mlp.up.",
    "mlp.down_proj.": "mlp.down.",
}

_VISION_BLOCK_LOAD = {
    "attn.qkv.": "self_attn.fused_qkv.",
    "attn.proj.": "self_attn.out.",
    "norm1.": "input_layernorm.",
    "norm2.": "post_attention_layernorm.",
    "mlp.fc1.": "mlp.gate.",
    "mlp.fc3.": "mlp.up.",
    "mlp.fc2.": "mlp.down.",
}


def _replace_prefix(tail: str, mapping: dict[str, str]) -> str:
    for released, canonical in mapping.items():
        if tail.startswith(released):
            return canonical + tail[len(released) :]
    return tail


def checkpoint_key_for_load(name: str) -> str:
    if name.startswith("model.embed_tokens."):
        return "model.token_embedding." + name[len("model.embed_tokens.") :]
    if name.startswith("model.layers."):
        rest = name[len("model.layers.") :]
        layer, _, tail = rest.partition(".")
        if tail:
            return "model.layers." + layer + "." + _replace_prefix(tail, _DECODER_PROJECTION_LOAD)
        return name
    if name.startswith("vision_tower.patch_embed.patchifier."):
        return "vision_tower.patch_embedding." + name[len("vision_tower.patch_embed.patchifier.") :]
    if name.startswith("vision_tower.post_trunk_norm."):
        return "vision_tower.final_layernorm." + name[len("vision_tower.post_trunk_norm.") :]
    if name.startswith("vision_tower.blocks."):
        rest = name[len("vision_tower.blocks.") :]
        index, _, tail = rest.partition(".")
        if tail:
            return "vision_tower.layers." + index + "." + _replace_prefix(tail, _VISION_BLOCK_LOAD)
        return name
    return name


__all__ = ["checkpoint_key_for_load"]
