# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..dinov2.checkpoint import checkpoint_key as dino_key


def checkpoint_key(name):
    if name.startswith("backbone.0.encoder.encoder."):
        return "backbone." + dino_key(name.removeprefix("backbone.0.encoder.encoder."))
    if name.startswith("backbone.0.projector.stages.0."):
        return (
            name.replace("backbone.0.projector.stages.0.", "projector.")
            .replace(".cv1.", ".conv1.")
            .replace(".cv2.", ".conv2.")
            .replace(".bn.", ".norm.")
            .replace(".m.", ".blocks.")
        )
    if name.startswith("segmentation_head."):
        return (
            name.replace(".query_features_block.norm_in.", ".query_layernorm.")
            .replace(".query_features_block.layers.0.", ".mlp.up.")
            .replace(".query_features_block.layers.2.", ".mlp.down.")
            .replace(".norm.", ".input_layernorm.")
        )
    name = name.removeprefix("transformer.")
    for src, dst in (
        ("self_attn.in_proj_", "self_attn.fused_qkv."),
        ("self_attn.out_proj.", "self_attn.out."),
        ("cross_attn.value_proj.", "cross_attn.v."),
        ("cross_attn.output_proj.", "cross_attn.out."),
        ("cross_attn.sampling_offsets.", "cross_attn.offset_projection."),
        ("cross_attn.attention_weights.", "cross_attn.weight_projection."),
        (".norm1.", ".input_layernorm."),
        (".norm2.", ".cross_layernorm."),
        (".norm3.", ".pre_mlp_layernorm."),
        (".linear1.", ".mlp.up."),
        (".linear2.", ".mlp.down."),
        ("decoder.norm.", "decoder.final_layernorm."),
    ):
        name = name.replace(src, dst)
    return name


def normalize(state):
    result = {}
    for k, v in state.items():
        owner = checkpoint_key(k)
        if owner in result:
            raise ValueError(f"Duplicate RF-DETR weight {owner}")
        result[owner] = v
    return result
