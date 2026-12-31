# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve released SEW-D projections and relative embedding owners."""

from ..sew.checkpoint import checkpoint_key as squeezed_checkpoint_key
from ..wav2vec2.checkpoint import encoder_checkpoint_key as acoustic_encoder_checkpoint_key


_LAYER_OWNERS = {
    "attention.self.query_proj": "self_attn.q",
    "attention.self.key_proj": "self_attn.k",
    "attention.self.value_proj": "self_attn.v",
    "attention.self.pos_query_proj": "self_attn.q_position",
    "attention.self.pos_key_proj": "self_attn.k_position",
    "attention.output.dense": "self_attn.out",
    "attention.output.LayerNorm": "self_attn_layer_norm",
    "intermediate.dense": "mlp.up",
    "output.dense": "mlp.down",
    "output.LayerNorm": "final_layernorm",
}
_ENCODER_OWNERS = {
    "rel_embeddings": "relative_embedding",
    "LayerNorm": "relative_layernorm",
}


def checkpoint_key(name):
    stack = "sew_d.encoder.encoder."
    if name.startswith(stack):
        child, _, leaf = name.removeprefix(stack).rpartition(".")
        if child.startswith("layer."):
            _, index, owner = child.split(".", 2)
            return f"sew_d.encoder.layers.{index}.{_LAYER_OWNERS.get(owner, owner)}.{leaf}"
        owner = _ENCODER_OWNERS.get(child)
        if owner is not None:
            return f"sew_d.encoder.position_embedding.{owner}.{leaf}"
    return squeezed_checkpoint_key(name, prefix="sew_d")


def normalize_checkpoint_state_dict(state_dict):
    normalized = {}
    for source, tensor in state_dict.items():
        target = checkpoint_key(source)
        if target in normalized:
            raise ValueError(f"Multiple checkpoint tensors resolve to SEW-D weight {target!r}")
        normalized[target] = tensor
    return normalized


def encoder_checkpoint_key(name):
    return acoustic_encoder_checkpoint_key(name, prefix="sew_d", normalize=checkpoint_key)
