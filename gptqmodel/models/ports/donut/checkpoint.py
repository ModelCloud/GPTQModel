# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate released Swin and mBART paths into the native document model."""

from ..mbart.checkpoint import checkpoint_key as mbart_checkpoint_key


_STAGE_PREFIX = "encoder.encoder.layers."
_DECODER_PREFIX = "decoder.model.decoder."
_PATCH_PREFIX = "encoder.embeddings."
_BLOCK_SLOTS = {
    "layernorm_before": "input_layernorm",
    "layernorm_after": "pre_mlp_layernorm",
}
_ATTENTION_SLOTS = {
    "logit_scale": "logit_scale", "continuous_position_bias_mlp": "position_bias",
    "query": "q", "key": "k", "value": "v",
    "relative_position_bias_table": "relative_position_bias", "relative_position_index": "relative_position_index",
}


def checkpoint_key(name):
    if name.startswith(_DECODER_PREFIX):
        return mbart_checkpoint_key("decoder." + name.removeprefix(_DECODER_PREFIX))
    if name == "decoder.lm_head.weight":
        return "lm_head.weight"
    if name.startswith("enc_to_dec_proj."):
        return "encoder_projection." + name.removeprefix("enc_to_dec_proj.")
    if name.startswith(_PATCH_PREFIX):
        return "encoder.patch_embedding." + name.removeprefix(_PATCH_PREFIX).removeprefix("patch_embeddings.").replace(
            "projection.", "proj.", 1,
        )
    if not name.startswith(_STAGE_PREFIX):
        return name
    stage, *tail = name.removeprefix(_STAGE_PREFIX).split(".")
    prefix = f"encoder.stages.{stage}"
    match tail:
        case ["blocks", block, "attention", "self", slot, *state] if slot in _ATTENTION_SLOTS:
            return ".".join((prefix, "layers", block, "self_attn", _ATTENTION_SLOTS[slot], *state))
        case ["blocks", block, "attention", "output", "dense", *state]:
            return ".".join((prefix, "layers", block, "self_attn", "out", *state))
        case ["blocks", block, "intermediate", "dense", *state]:
            return ".".join((prefix, "layers", block, "mlp", "up", *state))
        case ["blocks", block, "output", "dense", *state]:
            return ".".join((prefix, "layers", block, "mlp", "down", *state))
        case ["blocks", block, slot, *state] if slot in _BLOCK_SLOTS:
            return ".".join((prefix, "layers", block, _BLOCK_SLOTS[slot], *state))
        case ["downsample", *state]:
            return ".".join((prefix, "downsample", *state))
        case _:
            return name
