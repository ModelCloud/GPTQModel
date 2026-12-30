# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..deformable_detr.checkpoint import checkpoint_key as detector_key
from ..vit.checkpoint import checkpoint_key as vit_key


def checkpoint_key(name):
    if name.startswith("model.backbone.backbone."):
        key = vit_key(
            "vit."
            + name.removeprefix("model.backbone.backbone.")
            .replace(".gamma_1", ".attn_scale.weight")
            .replace(".gamma_2", ".mlp_scale.weight")
        )
        return (
            key.replace("vit.", "model.backbone.", 1)
            .replace(".encoder.layers.", ".layers.")
            .replace(".embedder.projection.", ".embedder.patch_embedding.")
            .replace(".attention.output.", ".self_attn.out.")
            .replace(".intermediate.fc1.", ".mlp.up.")
            .replace(".intermediate.fc2.", ".mlp.down.")
        )
    if name.startswith("model.backbone.projector.scale_layers.0."):
        if ".bottlenecks." in name:
            name = name.replace(".conv1.", ".0.").replace(".conv2.", ".1.")
        return name.replace("model.backbone.projector.scale_layers.0.", "model.projector.").replace(
            "projector_layer.", ""
        )
    if name.startswith("model.decoder.layers."):
        return detector_key(name.replace(".layer_norm.", ".pre_mlp_layernorm."))
    if name.startswith("bbox_embed."):
        return name.replace("bbox_embed.", "bbox_predictor.")
    if name.startswith("class_embed."):
        return name.replace("class_embed.", "class_labels_classifier.")
    return name
