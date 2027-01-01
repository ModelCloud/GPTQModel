# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..sam.checkpoint import checkpoint_key as sam_key


def checkpoint_key(name):
    if name.startswith("vision_encoder.backbone.blocks."):
        index, tail = name.removeprefix("vision_encoder.backbone.blocks.").split(".", 1)
        i = int(index)
        prefix = f"encoder.layers.{i - 10}" if i >= 10 else f"embeddings.blocks.{i}"
        tail = tail.replace("layer_norm1.", "input_layernorm.").replace("layer_norm2.", "post_attn_layernorm.")
        if tail.startswith("proj."):
            tail = "residual_projection." + tail[5:]
        name = prefix + "." + tail
    elif name.startswith("vision_encoder.backbone."):
        return (
            name.replace("vision_encoder.backbone.", "embeddings.")
            .replace("patch_embed.", "")
            .replace("pos_embed", "position_embeddings")
        )
    if ".mlp." in name:
        name = name.replace(".mlp.proj_in.", ".mlp.up.").replace(".mlp.proj_out.", ".mlp.down.")
    return sam_key(name.replace(".o_proj.", ".out."))


def vision_checkpoint_key(name):
    if name.startswith("backbone."):
        name = "vision_encoder." + name
    return checkpoint_key(name)
