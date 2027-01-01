# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

_EMBEDDINGS = {
    "mask_token": "mask_embedding",
    "cls_token": "class_embedding",
    "position_embeddings": "position_embedding",
    "patch_embeddings.projection": "patch_embedding",
}
_BLOCK = {
    "attention.q_proj": "self_attn.q",
    "attention.k_proj": "self_attn.k",
    "attention.v_proj": "self_attn.v",
    "attention.o_proj": "self_attn.out",
    "mlp.fc1": "mlp.up",
    "mlp.fc2": "mlp.down",
    "attention.attention.query": "self_attn.q",
    "attention.attention.key": "self_attn.k",
    "attention.attention.value": "self_attn.v",
    "attention.output.dense": "self_attn.out",
    "intermediate.dense": "mlp.up",
    "output.dense": "mlp.down",
    "layernorm_before": "input_layernorm",
    "layernorm_after": "post_attn_layernorm",
}


def checkpoint_key(name):
    if name.startswith("vit.embeddings."):
        field = name.removeprefix("vit.embeddings.")
        owner, _, leaf = field.rpartition(".")
        if not owner:
            return "vit.embedder." + _EMBEDDINGS.get(field, field)
        return f"vit.embedder.{_EMBEDDINGS.get(owner, owner)}.{leaf}"
    if name.startswith("vit.layers."):
        name = "vit.encoder.layer." + name.removeprefix("vit.layers.")
    if name.startswith("vit.encoder.layer."):
        index, _, field = name.removeprefix("vit.encoder.layer.").partition(".")
        owner, _, leaf = field.rpartition(".")
        return f"vit.encoder.layers.{index}.{_BLOCK.get(owner, owner)}.{leaf}"
    if name.startswith("vit.layernorm."):
        return "vit.final_layernorm." + name.removeprefix("vit.layernorm.")
    return name


def normalize_checkpoint_state(state_dict, *, key_fn=checkpoint_key):
    result = {}
    for key, value in state_dict.items():
        owner = key_fn(key)
        if owner in result:
            raise ValueError(f"Multiple ViT weights resolve to {owner!r}")
        result[owner] = value
    return result
