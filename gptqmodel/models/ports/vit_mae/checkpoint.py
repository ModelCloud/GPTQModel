# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.checkpoint import checkpoint_key as vit_key


_DECODER = {
    "decoder_embed": "input_projection",
    "decoder_norm": "final_layernorm",
    "decoder_pred": "prediction",
    "decoder_pos_embed": "position_embedding",
    "mask_token": "mask_embedding",
}


def checkpoint_key(name):
    if name.startswith("decoder.decoder_layers."):
        key = vit_key("vit.layers." + name.removeprefix("decoder.decoder_layers."))
        return "decoder." + key.removeprefix("vit.encoder.")
    if name.startswith("decoder."):
        owner, dot, leaf = name.removeprefix("decoder.").partition(".")
        return "decoder." + _DECODER.get(owner, owner) + dot + leaf
    return vit_key(name)


def normalize_checkpoint_state(state):
    result = {}
    for source, tensor in state.items():
        owner = checkpoint_key(source)
        if owner in result:
            raise ValueError(f"Multiple ViT-MAE weights resolve to {owner!r}")
        result[owner] = tensor
    return result


def encoder_checkpoint_key(name):
    return vit_key("vit." + name.removeprefix("vit.")).removeprefix("vit.")
