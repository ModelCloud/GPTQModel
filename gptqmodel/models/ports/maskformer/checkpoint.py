# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..detr.checkpoint import checkpoint_key as detr_key
from ..swin.checkpoint import checkpoint_key as swin_key


def checkpoint_key(name):
    if name.startswith(("pixel_level_module.", "transformer_module.")):
        name = "model." + name
    if name.startswith("model.pixel_level_module.encoder.model."):
        return swin_key("swin." + name.removeprefix("model.pixel_level_module.encoder.model."))
    if name.startswith("model.transformer_module."):
        return detr_key(name.replace("model.transformer_module.", "model.", 1)).removeprefix("model.")
    return name.removeprefix("model.pixel_level_module.encoder.").removeprefix("model.pixel_level_module.decoder.")


def normalize_checkpoint_state(state):
    result = {}
    for name, value in state.items():
        owner = checkpoint_key(name)
        if owner in result:
            raise ValueError(f"Duplicate MaskFormer tensor {owner}")
        result[owner] = value
    return result
