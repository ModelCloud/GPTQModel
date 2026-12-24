# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-key bridge for the Step-5 Preview text and vision towers."""

from __future__ import annotations

import pcre

from ..inkling2_loop.conversion import CheckpointRename


_VISION_BLOCK_LOAD = (
    (".attn.in_proj_weight", ".self_attn.fused_qkv.weight"),
    (".attn.in_proj_bias", ".self_attn.fused_qkv.bias"),
    (".attn.out_proj.", ".self_attn.out."),
    (".ln_1.", ".input_layernorm."),
    (".ln_2.", ".post_attention_layernorm."),
    (".ls_1.", ".layer_scale_1."),
    (".ls_2.", ".layer_scale_2."),
    (".mlp.c_fc.", ".mlp.up."),
    (".mlp.c_proj.", ".mlp.down."),
)

_VISION_LOAD = (
    ("vision_model.transformer.resblocks.", "vision_model.layers."),
    ("vision_model.conv1.", "vision_model.patch_embedding."),
    ("vision_model.ln_pre.", "vision_model.patch_layernorm."),
    ("vision_model.ln_post.", "vision_model.final_layernorm."),
    ("vision_model.positional_embedding", "vision_model.position_embedding"),
    ("vision_model.vit_downsampler1.", "vision_model.downsample.0."),
    ("vision_model.vit_downsampler2.", "vision_model.downsample.1."),
    ("vit_large_projector.", "modality_projector."),
)


_TEXT_LOAD = (
    ("model.embed_tokens.", "model.token_embedding."),
    ("model.norm.", "model.final_layernorm."),
    (".share_expert.gate_proj.", ".mlp.shared_experts.gate."),
    (".share_expert.up_proj.", ".mlp.shared_experts.up."),
    (".share_expert.down_proj.", ".mlp.shared_experts.down."),
    (".moe.gate_proj.weight", ".mlp.experts.gate"),
    (".moe.up_proj.weight", ".mlp.experts.up"),
    (".moe.down_proj.weight", ".mlp.experts.down"),
    (".moe.gate.", ".mlp.router."),
    (".moe.router_bias", ".mlp.router.bias"),
    (".mlp.gate_proj.", ".mlp.gate."),
    (".mlp.up_proj.", ".mlp.up."),
    (".mlp.down_proj.", ".mlp.down."),
    (".self_attn.q_proj.", ".self_attn.q."),
    (".self_attn.k_proj.", ".self_attn.k."),
    (".self_attn.v_proj.", ".self_attn.v."),
    (".self_attn.o_proj.", ".self_attn.out."),
    (".self_attn.g_proj.", ".self_attn.gate."),
    (".self_attn.sparse_indexer_q_norm.", ".self_attn.indexer.q_norm."),
    (".self_attn.sparse_indexer_k_norm.", ".self_attn.indexer.k_norm."),
    (".self_attn.sparse_indexer_q.", ".self_attn.indexer.q."),
    (".self_attn.sparse_indexer_k.", ".self_attn.indexer.k."),
    (".self_attn.sparse_indexer_z.", ".self_attn.indexer.z."),
    (".self_attn.sparse_indexer_w.", ".self_attn.indexer.w."),
)

_TEXT_SAVE = (
    ("model.token_embedding.", "model.embed_tokens."),
    ("model.final_layernorm.", "model.norm."),
    (".mlp.shared_experts.gate.", ".share_expert.gate_proj."),
    (".mlp.shared_experts.up.", ".share_expert.up_proj."),
    (".mlp.shared_experts.down.", ".share_expert.down_proj."),
    (".mlp.experts.gate", ".moe.gate_proj.weight"),
    (".mlp.experts.up", ".moe.up_proj.weight"),
    (".mlp.experts.down", ".moe.down_proj.weight"),
    (".mlp.router.bias", ".moe.router_bias"),
    (".mlp.router.", ".moe.gate."),
    (".mlp.gate.", ".mlp.gate_proj."),
    (".mlp.up.", ".mlp.up_proj."),
    (".mlp.down.", ".mlp.down_proj."),
    (".self_attn.q.", ".self_attn.q_proj."),
    (".self_attn.k.", ".self_attn.k_proj."),
    (".self_attn.v.", ".self_attn.v_proj."),
    (".self_attn.out.", ".self_attn.o_proj."),
    (".self_attn.gate.", ".self_attn.g_proj."),
    (".self_attn.indexer.q_norm.", ".self_attn.sparse_indexer_q_norm."),
    (".self_attn.indexer.k_norm.", ".self_attn.sparse_indexer_k_norm."),
    (".self_attn.indexer.q.", ".self_attn.sparse_indexer_q."),
    (".self_attn.indexer.k.", ".self_attn.sparse_indexer_k."),
    (".self_attn.indexer.z.", ".self_attn.sparse_indexer_z."),
    (".self_attn.indexer.w.", ".self_attn.sparse_indexer_w."),
)


def _replace_once(name: str, source: str, target: str) -> str:
    return name.replace(source, target, 1) if source in name else name


def step5_checkpoint_key_for_load(name: str) -> str:
    """Map a released Step-5 tensor key to its canonical runtime path."""

    result = name
    for source, target in (*_VISION_LOAD, *_VISION_BLOCK_LOAD, *_TEXT_LOAD):
        result = _replace_once(result, source, target)
    return result


def step5_checkpoint_key_for_save(name: str) -> str:
    """Map a canonical runtime tensor path back to the released spelling."""

    result = name
    if result.startswith("vision_model.layers."):
        for released, runtime in _VISION_BLOCK_LOAD:
            result = _replace_once(result, runtime, released)
    for released, runtime in _VISION_LOAD:
        result = _replace_once(result, runtime, released)
    for source, target in _TEXT_SAVE:
        result = _replace_once(result, source, target)
    return result


def checkpoint_mapping() -> list[CheckpointRename]:
    """Ordered package-engine renames from released keys to runtime keys."""

    renames = []
    for source, target in (*_VISION_LOAD, *_VISION_BLOCK_LOAD, *_TEXT_LOAD):
        pattern = pcre.escape(source)
        if not source.endswith("."):
            pattern += "$"
        renames.append(
            CheckpointRename(
                source_patterns=pattern,
                target_patterns=target,
            )
        )
    return renames


__all__ = [
    "checkpoint_mapping",
    "step5_checkpoint_key_for_load",
    "step5_checkpoint_key_for_save",
]
