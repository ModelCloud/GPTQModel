# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..detr.checkpoint import checkpoint_key as detr_key


def checkpoint_key(name):
    if name.startswith("class_embed."):
        return "class_labels_classifier." + name.removeprefix("class_embed.")
    name = name.replace("model.backbone.conv_encoder.model._backbone.", "model.backbone.")
    if name.startswith("model.decoder.layers."):
        for owner, norm in (("self_attn", "input_layernorm"), ("cross_attn", "cross_attn_layer_norm")):
            prefix = f".{owner}.{owner}"
            name = name.replace(prefix + "_layer_norm.", f".{norm}.")
            for src, dst in (
                ("query_content_proj", "q"),
                ("key_content_proj", "k"),
                ("value_proj", "v"),
                ("query_pos_proj", "query_position"),
                ("key_pos_proj", "key_position"),
                ("query_pos_sine_proj", "query_sine"),
            ):
                name = name.replace(prefix + "_" + src + ".", f".{owner}.{dst}.")
            name = name.replace(prefix + ".output_proj.", f".{owner}.out.")
        name = name.replace(".mlp.final_layer_norm.", ".pre_mlp_layernorm.")
    elif name.startswith("model.encoder.layers."):
        name = name.replace(".activation_fn.", ".mlp.activation_fn.")
    return detr_key(name.replace(".activation_fn.", ".act_fn."))
