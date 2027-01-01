# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..chinese_clip.checkpoint import checkpoint_key as text_key
from ..donut.checkpoint import checkpoint_key as window_key


def checkpoint_key(name):
    if name.startswith("audio_model.audio_encoder."):
        key = name.removeprefix("audio_model.audio_encoder.")
        if key.startswith("layers."):
            return window_key("encoder.encoder." + key)
        if key.startswith("norm."):
            return "final_layernorm." + key.removeprefix("norm.")
        return key.replace("patch_embed.", "encoder.patch_embedding.")
    return text_key(name)


def audio_checkpoint_key(name):
    if name.startswith("audio_encoder."):
        name = "audio_model." + name
    return checkpoint_key(name)
