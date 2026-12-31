# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from .configuration import TINY_DEPTHS


_FIELDS = {
    "layernorm_before": "input_layernorm",
    "layernorm_after": "post_attn_layernorm",
    "attn.qkv": "self_attn.fused_qkv",
    "attn.proj": "self_attn.out",
    "proj": "residual_projection",
    "mlp.fc1": "mlp.up",
    "mlp.fc2": "mlp.down",
}


def checkpoint_key(name):
    if name.startswith("decoder.decoder_block.layers."):
        index, tail = name.removeprefix("decoder.decoder_block.layers.").split(".", 1)
        owner, _, leaf = tail.rpartition(".")
        return f"decoder.layers.{index}.{_FIELDS.get(owner, owner)}.{leaf}"
    name = name.removeprefix("hiera.")
    if name.startswith("encoder.stages."):
        stage, layers, index, tail = name.removeprefix("encoder.stages.").split(".", 3)
        stage, index = int(stage), int(index)
        if layers != "layers" or not 0 <= stage < len(TINY_DEPTHS) or not 0 <= index < TINY_DEPTHS[stage]:
            raise ValueError(f"Invalid Hiera Tiny layer {name!r}")
        owner, _, leaf = tail.rpartition(".")
        offset = sum(TINY_DEPTHS[:stage]) + index
        return f"encoder.layers.{offset}.{_FIELDS.get(owner, owner)}.{leaf}"
    if name == "embeddings.position_embeddings":
        return "embeddings.position_embedding"
    if name.startswith("embeddings.patch_embeddings.projection."):
        return "embeddings.patch_embedding." + name.rsplit(".", 1)[1]
    if name.startswith("pooler.layernorm."):
        return "final_layernorm." + name.rsplit(".", 1)[1]
    return name


def normalize_checkpoint_state(state_dict):
    result = {}
    for source, value in state_dict.items():
        owner = checkpoint_key(source)
        if owner in result:
            raise ValueError(f"Multiple Hiera weights resolve to {owner!r}")
        result[owner] = value
    return result
