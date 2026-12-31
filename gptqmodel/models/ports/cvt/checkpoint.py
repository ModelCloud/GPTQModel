# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.checkpoint import checkpoint_key as vit_key


def checkpoint_key(name):
    name = name.removeprefix("cvt.").removeprefix("encoder.")
    name = name.replace(".embedding.convolution_embeddings.projection.", ".embedder.projection.")
    name = name.replace(".embedding.convolution_embeddings.normalization.", ".embedder.norm.")
    if name.endswith(".cls_token"):
        return name.removesuffix(".cls_token") + ".embedder.class_embedding"
    if ".layers." not in name:
        return name
    stage, layer = name.split(".layers.", 1)
    for source, dest in (("query", "q"), ("key", "k"), ("value", "v")):
        base = f"attention.attention.convolution_projection_{source}.convolution_projection."
        layer = layer.replace(base + "convolution.", f"self_attn.spatial_{dest}.conv.")
        layer = layer.replace(base + "normalization.", f"self_attn.spatial_{dest}.norm.")
    layer = layer.replace(".attention.attention.projection_", ".attention.attention.")
    return stage + "." + vit_key("vit.layers." + layer).removeprefix("vit.encoder.")


def normalize_checkpoint_state(state):
    result = {}
    for name, value in state.items():
        owner = checkpoint_key(name)
        if owner in result:
            raise ValueError(f"Duplicate CvT tensor {owner}")
        result[owner] = value
    return result
