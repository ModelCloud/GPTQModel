# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

_EMBEDDINGS = {
    "cls_token": "class_embedding",
    "mask_token": "mask_embedding",
    "register_tokens": "register_embedding",
    "patch_embeddings": "patch_embedding",
}
_BLOCK = {
    "norm1": "input_layernorm",
    "norm2": "post_attn_layernorm",
    "attention.q_proj": "self_attn.q",
    "attention.k_proj": "self_attn.k",
    "attention.v_proj": "self_attn.v",
    "attention.o_proj": "self_attn.out",
    "mlp.up_proj": "mlp.up",
    "mlp.down_proj": "mlp.down",
    "layer_scale1": "attn_scale",
    "layer_scale2": "mlp_scale",
}


def checkpoint_key(name):
    name = name.replace(".attention_scale.", ".attn_scale.")
    if name.startswith("model.layer."):
        name = name.removeprefix("model.")
    root, _, rest = name.partition(".")
    if root == "embeddings":
        node, sep, leaf = rest.partition(".")
        return f"embedder.{_EMBEDDINGS.get(node, node)}{sep}{leaf}"
    if root == "norm":
        return f"final_layernorm.{rest}"
    if root == "layer":
        index, _, path = rest.partition(".")
        node, _, leaf = path.rpartition(".")
        if leaf == "lambda1":
            leaf = "weight"
        return f"encoder.layers.{index}.{_BLOCK.get(node, node)}.{leaf}"
    return name


def normalize_checkpoint_state(state):
    result = {}
    for key, value in state.items():
        owner = checkpoint_key(key)
        if owner in result:
            raise ValueError(f"Duplicate DINOv3 tensor for {owner}")
        result[owner] = value
    return result
