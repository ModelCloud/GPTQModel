# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-key bridge for the Step3-VL-10B / Step Robotics family."""

from __future__ import annotations

from ..inkling2_loop.conversion import CheckpointRename


_TEXT_LOAD = (
    (".embed_tokens.", ".token_embedding."),
    (".self_attn.q_proj.", ".self_attn.q."),
    (".self_attn.k_proj.", ".self_attn.k."),
    (".self_attn.v_proj.", ".self_attn.v."),
    (".self_attn.o_proj.", ".self_attn.out."),
    (".mlp.gate_proj.", ".mlp.gate."),
    (".mlp.up_proj.", ".mlp.up."),
    (".mlp.down_proj.", ".mlp.down."),
)

_TEXT_SAVE = (
    (".token_embedding.", ".embed_tokens."),
    (".self_attn.q.", ".self_attn.q_proj."),
    (".self_attn.k.", ".self_attn.k_proj."),
    (".self_attn.v.", ".self_attn.v_proj."),
    (".self_attn.out.", ".self_attn.o_proj."),
    (".mlp.gate.", ".mlp.gate_proj."),
    (".mlp.up.", ".mlp.up_proj."),
    (".mlp.down.", ".mlp.down_proj."),
)

_VISION_BLOCK_LOAD = (
    (".ln_1.", ".input_layernorm."),
    (".ln_2.", ".post_attention_layernorm."),
    (".ls_1.", ".layer_scale_1."),
    (".ls_2.", ".layer_scale_2."),
    (".attn.in_proj_weight", ".self_attn.fused_qkv.weight"),
    (".attn.in_proj_bias", ".self_attn.fused_qkv.bias"),
    (".attn.out_proj.", ".self_attn.out."),
    (".mlp.c_fc.", ".mlp.up."),
    (".mlp.c_proj.", ".mlp.down."),
)

_VISION_BLOCK_SAVE = (
    (".input_layernorm.", ".ln_1."),
    (".post_attention_layernorm.", ".ln_2."),
    (".layer_scale_1.", ".ls_1."),
    (".layer_scale_2.", ".ls_2."),
    (".self_attn.fused_qkv.weight", ".attn.in_proj_weight"),
    (".self_attn.fused_qkv.bias", ".attn.in_proj_bias"),
    (".self_attn.out.", ".attn.out_proj."),
    (".mlp.up.", ".mlp.c_fc."),
    (".mlp.down.", ".mlp.c_proj."),
)

_VISION_LOAD = (
    (".conv1.", ".patch_embedding."),
    (".positional_embedding", ".position_embedding"),
    (".ln_pre.", ".patch_layernorm."),
    (".transformer.resblocks.", ".layers."),
    (".vit_downsampler1.", ".downsample.0."),
    (".vit_downsampler2.", ".downsample.1."),
)

_VISION_SAVE = (
    (".patch_embedding.", ".conv1."),
    (".position_embedding", ".positional_embedding"),
    (".patch_layernorm.", ".ln_pre."),
    (".layers.", ".transformer.resblocks."),
    (".downsample.0.", ".vit_downsampler1."),
    (".downsample.1.", ".vit_downsampler2."),
)

_LOAD_PREFIX = (
    ("model.embed_tokens.", "model.language_model.token_embedding."),
    ("model.layers.", "model.language_model.layers."),
    ("model.norm.", "model.language_model.norm."),
    ("vision_model.", "model.vision_model."),
    ("vit_large_projector.", "model.modality_projector."),
    ("model.vit_large_projector.", "model.modality_projector."),
)

def _replace_once(name: str, source: str, target: str) -> str:
    return name.replace(source, target, 1) if source in name else name


def _replace_prefix(name: str, source: str, target: str) -> str:
    if name.startswith(source):
        return target + name[len(source):]
    return name


def step_robotics_checkpoint_key_for_load(name: str) -> str:
    """Map a released or wrapper Step3-VL key to its canonical runtime path."""

    result = name
    for source, target in _LOAD_PREFIX:
        if result.startswith(source):
            result = target + result[len(source):]
            break
    if result.startswith("model.language_model."):
        for source, target in _TEXT_LOAD:
            result = _replace_once(result, source, target)
    elif result.startswith("model.vision_model."):
        for source, target in (*_VISION_LOAD, *_VISION_BLOCK_LOAD):
            result = _replace_once(result, source, target)
    return result


def step_robotics_checkpoint_key_for_save(name: str) -> str:
    """Map a canonical runtime Step3-VL key back to the released spelling."""

    result = name
    if result.startswith("model.language_model.token_embedding."):
        return "model.embed_tokens." + result[
            len("model.language_model.token_embedding.") :
        ]
    if result.startswith("model.language_model.norm."):
        return "model.norm." + result[len("model.language_model.norm.") :]
    if result.startswith("model.language_model."):
        for source, target in _TEXT_SAVE:
            if source == ".token_embedding.":
                continue
            result = _replace_once(result, source, target)
        result = "model." + result[len("model.language_model.") :]
    elif result.startswith("model.vision_model."):
        for source, target in (*_VISION_BLOCK_SAVE, *_VISION_SAVE):
            result = _replace_once(result, source, target)
        result = "vision_model." + result[len("model.vision_model.") :]
    elif result.startswith("model.modality_projector."):
        result = "vit_large_projector." + result[
            len("model.modality_projector.") :
        ]
    return result


def checkpoint_mapping() -> list[CheckpointRename]:
    """Ordered package-engine renames from released keys to runtime keys."""

    renames: list[CheckpointRename] = []

    def add(source: str, target: str) -> None:
        renames.append(CheckpointRename(source_patterns=source, target_patterns=target))

    add(r"^model\.embed_tokens\.", "model.language_model.token_embedding.")
    add(r"^model\.norm\.", "model.language_model.norm.")
    add(r"^model\.layers\.", "model.language_model.layers.")
    add(r"^model\.language_model\.embed_tokens\.", "model.language_model.token_embedding.")
    add(r"\.self_attn\.q_proj\.", ".self_attn.q.")
    add(r"\.self_attn\.k_proj\.", ".self_attn.k.")
    add(r"\.self_attn\.v_proj\.", ".self_attn.v.")
    add(r"\.self_attn\.o_proj\.", ".self_attn.out.")
    add(r"\.mlp\.gate_proj\.", ".mlp.gate.")
    add(r"\.mlp\.up_proj\.", ".mlp.up.")
    add(r"\.mlp\.down_proj\.", ".mlp.down.")
    add(r"^vision_model\.", "model.vision_model.")
    add(r"^model\.vit_large_projector\.", "model.modality_projector.")
    add(r"^vit_large_projector\.", "model.modality_projector.")
    add(r"\.conv1\.", ".patch_embedding.")
    add(r"\.positional_embedding$", ".position_embedding")
    add(r"\.ln_pre\.", ".patch_layernorm.")
    add(r"\.transformer\.resblocks\.", ".layers.")
    add(r"\.attn\.in_proj_weight$", ".self_attn.fused_qkv.weight")
    add(r"\.attn\.in_proj_bias$", ".self_attn.fused_qkv.bias")
    add(r"\.attn\.out_proj\.", ".self_attn.out.")
    add(r"\.ln_1\.", ".input_layernorm.")
    add(r"\.ln_2\.", ".post_attention_layernorm.")
    add(r"\.ls_1\.", ".layer_scale_1.")
    add(r"\.ls_2\.", ".layer_scale_2.")
    add(r"\.mlp\.c_fc\.", ".mlp.up.")
    add(r"\.mlp\.c_proj\.", ".mlp.down.")
    add(r"\.vit_downsampler1\.", ".downsample.0.")
    add(r"\.vit_downsampler2\.", ".downsample.1.")
    return renames


__all__ = [
    "checkpoint_mapping",
    "step_robotics_checkpoint_key_for_load",
    "step_robotics_checkpoint_key_for_save",
]
