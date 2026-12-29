# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.checkpoint import checkpoint_key as vit_key


_LAYER_FIELDS = {
    "relative_position_bias.relative_position_bias_table": "self_attn.relative_position_bias",
    "lambda_1": "attn_scale.weight",
    "lambda_2": "mlp_scale.weight",
    "attention.attention.relative_position_bias.relative_position_bias_table": "self_attn.relative_position_bias",
    "attention.attention.relative_position_bias.relative_position_index": "self_attn.relative_position_index",
}


def checkpoint_key(name):
    name = name.replace(".attention_scale.", ".attn_scale.")
    if name.startswith("beit.layers."):
        name = "beit.encoder.layer." + name.removeprefix("beit.layers.")
    if name.startswith("beit.encoder.layer."):
        index, _, field = name.removeprefix("beit.encoder.layer.").partition(".")
        if field in _LAYER_FIELDS:
            return f"beit.encoder.layers.{index}.{_LAYER_FIELDS[field]}"
    if name.startswith("beit.pooler.layernorm."):
        return "beit.final_layernorm." + name.removeprefix("beit.pooler.layernorm.")
    if name.startswith("beit."):
        return "beit." + vit_key("vit." + name.removeprefix("beit.")).removeprefix("vit.")
    return name


def normalize_checkpoint_state(state_dict):
    result = {}
    for source, value in state_dict.items():
        owner = checkpoint_key(source)
        if owner in result:
            raise ValueError(f"Multiple BEiT weights resolve to {owner!r}")
        result[owner] = value
    return result
