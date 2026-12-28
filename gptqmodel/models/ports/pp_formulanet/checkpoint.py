# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve released SAM vision and Fairseq text tensor paths."""

from ..mbart.checkpoint import checkpoint_key as mbart_checkpoint_key


_ENCODER = "model.encoder."
_VISION_PATHS = {
    "patch_embed.projection": "patch_embedding.proj",
    "neck.layer_norm1": "neck.input_layernorm",
    "neck.layer_norm2": "neck.post_attention_layernorm",
}
_VISION_LAYER_PATHS = {
    "attn.qkv": "self_attn.fused_qkv",
    "attn.proj": "self_attn.out",
    "attn": "self_attn",
    "mlp.lin1": "mlp.up",
    "mlp.lin2": "mlp.down",
    "layer_norm1": "input_layernorm",
    "layer_norm2": "post_attention_layernorm",
}


def checkpoint_key(name):
    if name.startswith("model.decoder."):
        return mbart_checkpoint_key(name)
    if not name.startswith(_ENCODER):
        return name
    path = name.removeprefix(_ENCODER)
    if path == "pos_embed":
        return _ENCODER + "position_embedding"
    if path.startswith("multi_modal_projector."):
        return _ENCODER + "projector." + path.removeprefix("multi_modal_projector.")
    module, _, leaf = path.rpartition(".")
    if module.startswith("layers."):
        index, _, slot = module.removeprefix("layers.").partition(".")
        return f"{_ENCODER}layers.{index}.{_VISION_LAYER_PATHS.get(slot, slot)}.{leaf}"
    return f"{_ENCODER}{_VISION_PATHS.get(module, module)}.{leaf}"
