# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map the released Florence-2 names to the native image and BART stacks."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


_PROJECTOR = {
    "image_position_embed.column_embeddings.weight": "column_embedding.weight",
    "image_position_embed.row_embeddings.weight": "row_embedding.weight",
    "image_projection.weight": "proj.weight",
    "image_proj_norm.weight": "norm.weight",
    "image_proj_norm.bias": "norm.bias",
    "visual_temporal_embed.pos_idx_to_embed": "temporal_embedding",
}
_VISION_LAYER = {
    "conv1": "attn_conv",
    "conv2": "mlp_conv",
    "norm1": "input_layernorm",
    "norm2": "pre_mlp_layernorm",
    "qkv": "fused_qkv",
    "channel_attn": "self_attn",
    "window_attn": "self_attn",
    "ffn": "mlp",
    "fc1": "up",
    "fc2": "down",
    "proj": "out",
}


def checkpoint_key(name):
    if name.startswith(("vision_tower.", "multi_modal_projector.", "language_model.")):
        name = "model." + name
    if name.startswith("model.vision_tower.stages."):
        return name.replace(".attention_conv.", ".attn_conv.").replace(".self_attn.qkv.", ".self_attn.fused_qkv.")
    if name.startswith("model.language_model."):
        return canonicalize_checkpoint_key(
            name.replace(".fc1.", ".up.").replace(".fc2.", ".down.")
            .replace(".final_layer_norm.", ".final_layernorm.")
        )
    if name.startswith("model.multi_modal_projector."):
        prefix = "model.multi_modal_projector."
        return prefix + _PROJECTOR.get(name.removeprefix(prefix), name.removeprefix(prefix))
    if name.startswith("model.vision_tower.convs."):
        return name.replace(".convs.", ".patch_projections.").replace(".conv.", ".proj.")
    if name.startswith("model.vision_tower.blocks."):
        parts = name.split(".")
        parts[2] = "stages"
        parts[5] = "0" if parts[5] == "spatial_block" else "1"
        parts[6:] = [_VISION_LAYER.get(part, part) for part in parts[6:]]
        return ".".join(parts)
    return name
