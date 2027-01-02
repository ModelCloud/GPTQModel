# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate RT-DETRv2 ResNet and attention keys at checkpoint ingress."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


def checkpoint_key(name):
    if name.startswith("model.backbone.model."):
        name = name.replace("model.backbone.model.embedder.embedder.", "model.backbone.stem.", 1)
        name = name.replace("model.backbone.model.encoder.stages.", "model.backbone.stages.", 1)
        return (name.replace(".layers.", ".").replace(".layer.", ".convolutions.")
                .replace(".convolution.", ".conv.").replace(".normalization.", ".norm."))

    if name.startswith(("bbox_embed.", "class_embed.")):
        return "model.decoder." + name
    name = name.replace("model.encoder.encoder.0.layers.", "model.encoder.layers.", 1)
    name = name.replace("model.encoder.aifi.0.layers.", "model.encoder.layers.", 1)
    if name.startswith(("model.encoder.layers.", "model.decoder.layers.")):
        for source, target in (
            (".encoder_attn.", ".cross_attn."),
            (".encoder_attn_layer_norm.", ".cross_attn_layer_norm."),
            (".cross_attn.attention_weights.", ".cross_attn.sampling_weights."),
            (".cross_attn.value_proj.", ".cross_attn.v."),
            (".cross_attn.output_proj.", ".cross_attn.out."),
            (".cross_attn.n_points_scale", ".cross_attn.num_points_scale"),
            (".self_attn_layer_norm.", ".input_layernorm."),
            (".final_layer_norm.", ".pre_mlp_layernorm."),
            (".self_attn.o_proj.", ".self_attn.out."),
            (".mlp.fc1.", ".mlp.up."),
            (".mlp.fc2.", ".mlp.down."),
            (".fc1.", ".mlp.up."),
            (".fc2.", ".mlp.down."),
        ):
            name = name.replace(source, target)
    return canonicalize_checkpoint_key(name)


def base_checkpoint_key(name):
    return checkpoint_key(name if name.startswith("model.") else "model." + name)
