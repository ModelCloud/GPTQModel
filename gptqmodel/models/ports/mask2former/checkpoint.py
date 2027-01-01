# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..detr.checkpoint import checkpoint_key as detr_key
from ..grounding_dino.checkpoint import checkpoint_key as deformable_key
from ..swin.checkpoint import checkpoint_key as swin_key


def checkpoint_key(name):
    if name.startswith(("pixel_level_module.", "transformer_module.")):
        name = "model." + name
    if name.startswith("model.pixel_level_module.encoder."):
        tail = name.removeprefix("model.pixel_level_module.encoder.")
        if tail.startswith("hidden_states_norms.stage"):
            stage, slot = tail.removeprefix("hidden_states_norms.stage").split(".")
            return f"hidden_states_norms.{int(stage) - 1}.{slot}"
        return swin_key("swin." + tail)
    if name.startswith("model.pixel_level_module.decoder."):
        tail = name.removeprefix("model.pixel_level_module.decoder.")
        if tail.startswith("encoder.layers."):
            return "pyramid." + deformable_key("model." + tail).removeprefix("model.encoder.")
        return "pyramid." + tail.replace("adapter_1.", "lateral.proj.").replace("layer_1.", "lateral.block.")
    if name.startswith("model.transformer_module."):
        tail = name.removeprefix("model.transformer_module.")
        if tail.startswith("decoder.mask_predictor."):
            return tail.removeprefix("decoder.mask_predictor.")
        if ".cross_attn." in tail:
            return tail
        return detr_key("model." + tail).removeprefix("model.")
    return name


def normalize_checkpoint_state(state):
    result = {}
    for name, value in state.items():
        owner = checkpoint_key(name)
        if owner in result:
            raise ValueError(f"Duplicate Mask2Former tensor {owner}")
        result[owner] = value
    return result
