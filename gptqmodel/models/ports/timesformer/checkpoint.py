# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..vit.checkpoint import checkpoint_key as vit_key


def checkpoint_key(name):
    if name.startswith("timesformer."):
        path = name.removeprefix("timesformer.")
        path = path.replace("embeddings.time_embeddings", "embedder.time_embedding")
        path = path.replace(".temporal_attention.attention.qkv.", ".temporal_attn.fused_qkv.")
        path = path.replace(".temporal_attention.output.dense.", ".temporal_attn.out.")
        path = path.replace(".temporal_dense.", ".temporal_projection.")
        path = path.replace(".attention.attention.qkv.", ".self_attn.fused_qkv.")
        return "timesformer." + vit_key("vit." + path).removeprefix("vit.")
    return name


def feature_key(name):
    path = name.removeprefix("timesformer.")
    return checkpoint_key("timesformer." + path).removeprefix("timesformer.")


def normalize_checkpoint_state(state, *, key_fn=checkpoint_key):
    normalized = {}
    for source, tensor in state.items():
        owner = key_fn(source)
        if owner in normalized:
            raise ValueError(f"Multiple TimeSformer tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized
