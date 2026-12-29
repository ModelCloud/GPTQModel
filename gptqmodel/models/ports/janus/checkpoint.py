# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map released Janus keys to their native owners."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


IMAGE_GENERATION_PREFIXES = ("model.vqmodel.", "model.generation_")

_VISION_LEAF_NAMES = {
    "layer_norm1": "input_layernorm",
    "layer_norm2": "post_attention_layernorm",
    "post_layernorm": "final_layernorm",
    "projection_layer": "out",
    "fc1": "up",
    "fc2": "down",
}


def vision_checkpoint_key(name):
    return canonicalize_checkpoint_key(".".join(_VISION_LEAF_NAMES.get(part, part) for part in name.split(".")))


def checkpoint_key(name):
    if name.startswith("model.vision_model."):
        return "model.vision_tower." + vision_checkpoint_key(name.removeprefix("model.vision_model."))
    if name.startswith("model.aligner.fc1."):
        return "model.modality_projector.projections.0." + name.removeprefix("model.aligner.fc1.")
    if name.startswith("model.aligner.hidden_layers."):
        layer, _, field = name.removeprefix("model.aligner.hidden_layers.").partition(".")
        return f"model.modality_projector.projections.{int(layer) + 1}.{field}"
    return canonicalize_checkpoint_key(name)


def normalized_state(state_dict, key_for_load=checkpoint_key):
    translated = {}
    for name, tensor in state_dict.items():
        if name.startswith(IMAGE_GENERATION_PREFIXES):
            continue
        owner = key_for_load(name)
        if owner in translated:
            raise ValueError(f"Multiple Janus checkpoint tensors resolve to {owner!r}")
        translated[owner] = tensor
    return translated
