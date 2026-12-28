# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Adapt released tensor paths before materializing native modules."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


_VISION_PATHS = (
    ("embeddings.patch_embedding.", "patch_embedding."),
    ("encoder.layers.", "layers."),
    ("post_layernorm.", "final_layernorm."),
)
_VISION_COMPONENTS = {
    "layer_norm1": "input_layernorm",
    "layer_norm2": "post_attention_layernorm",
    "fc1": "up",
    "fc2": "down",
}


def vision_checkpoint_key(name):
    for old, new in _VISION_PATHS:
        if name.startswith(old):
            name = new + name[len(old):]
            break
    return canonicalize_checkpoint_key(".".join(_VISION_COMPONENTS.get(name, name) for name in name.split(".")))


def checkpoint_key(name):
    if name.startswith("model.vision_model."):
        return "model.vision_tower." + vision_checkpoint_key(name.removeprefix("model.vision_model."))
    if name.startswith("model.projector.readout."):
        return "model.modality_projector." + name.removeprefix("model.projector.readout.")
    return canonicalize_checkpoint_key(name)


def normalized_state(state_dict, key_for_load=checkpoint_key):
    result = {}
    for key, tensor in state_dict.items():
        name = key_for_load(key)
        if name in result:
            raise ValueError(f"Multiple VideoLLaMA3 checkpoint tensors resolve to {name!r}")
        result[name] = tensor
    return result
