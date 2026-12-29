# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate released Depth Anything weights to native tensor owners."""

_EMBEDDINGS = {
    "cls_token": "class_embedding",
    "mask_token": "mask_embedding",
    "position_embeddings": "position_embedding",
    "patch_embeddings.projection.weight": "patch_embedding.weight",
    "patch_embeddings.projection.bias": "patch_embedding.bias",
}
_BLOCK_OWNERS = {
    "attention.attention.query": "self_attn.q",
    "attention.attention.key": "self_attn.k",
    "attention.attention.value": "self_attn.v",
    "attention.output.dense": "self_attn.out",
    "attention.q_proj": "self_attn.q",
    "attention.k_proj": "self_attn.k",
    "attention.v_proj": "self_attn.v",
    "attention.o_proj": "self_attn.out",
    "norm1": "input_layernorm",
    "norm2": "post_attn_layernorm",
    "layer_scale1": "attn_scale",
    "layer_scale2": "mlp_scale",
    "mlp.fc1": "mlp.up",
    "mlp.fc2": "mlp.down",
}


def checkpoint_key(name):
    name = name.replace(".attention_scale.", ".attn_scale.")
    if name.startswith("backbone.embeddings."):
        raw = name.removeprefix("backbone.embeddings.")
        return f"backbone.embedder.{_EMBEDDINGS.get(raw, raw)}"
    if name.startswith("backbone.encoder.layer."):
        layer, _, path = name.removeprefix("backbone.encoder.layer.").partition(".")
        owner, _, leaf = path.rpartition(".")
        if leaf == "lambda1":
            leaf = "weight"
        return f"backbone.encoder.layers.{layer}.{_BLOCK_OWNERS.get(owner, owner)}.{leaf}"
    if name.startswith("backbone.layernorm."):
        return "backbone.final_layernorm." + name.removeprefix("backbone.layernorm.")
    if name.startswith("head."):
        return "depth_head." + name.removeprefix("head.")
    if name.startswith("neck."):
        return (
            name.replace("neck.reassemble_stage.layers.", "neck.reassembly.")
            .replace("neck.fusion_stage.layers.", "neck.fusion.")
            .replace("neck.convs.", "neck.laterals.")
            .replace(".residual_layer1.", ".skip_residual.")
            .replace(".residual_layer2.", ".refine_residual.")
            .replace(".convolution1.", ".conv1.")
            .replace(".convolution2.", ".conv2.")
        )
    return name


def normalize_checkpoint_state(state_dict):
    translated = {}
    for name, tensor in state_dict.items():
        key = checkpoint_key(name)
        if key in translated:
            raise ValueError(f"Multiple Depth Anything tensors resolve to {key!r}")
        translated[key] = tensor
    return translated
