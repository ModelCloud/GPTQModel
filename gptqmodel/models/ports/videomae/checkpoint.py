# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..vit.checkpoint import checkpoint_key as vit_key


def checkpoint_key(name):
    if name.startswith("decoder.decoder_layers."):
        block = checkpoint_key("videomae.encoder.layer." + name.removeprefix("decoder.decoder_layers."))
        return "decoder." + block.removeprefix("videomae.encoder.")
    if name == "mask_token":
        return "decoder.mask_embedding"
    if name == "encoder_to_decoder.weight":
        return "decoder.input_projection.weight"
    if name.startswith("decoder.norm."):
        return "decoder.final_layernorm." + name.removeprefix("decoder.norm.")
    if name.startswith("decoder.head."):
        return "decoder.prediction." + name.removeprefix("decoder.head.")
    if name.startswith(("embeddings.", "encoder.layer.", "layers.", "layernorm.")):
        name = "videomae." + name
    if name.startswith("videomae."):
        path = name.removeprefix("videomae.")
        path = path.replace(".attention.attention.q_bias", ".attention.attention.query.bias")
        path = path.replace(".attention.attention.v_bias", ".attention.attention.value.bias")
        return "videomae." + vit_key("vit." + path).removeprefix("vit.")
    return name


def normalize_checkpoint_state(state):
    normalized = {}
    for source, tensor in state.items():
        owner = checkpoint_key(source)
        if owner in normalized:
            raise ValueError(f"Multiple VideoMAE tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized
