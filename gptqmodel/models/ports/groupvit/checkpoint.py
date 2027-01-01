# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..clipseg.checkpoint import checkpoint_key as clip_key


def checkpoint_key(key):
    return clip_key(
        key.replace("vision_model.encoder.stages.", "vision_model.stages.")
        .replace("vision_model.embeddings.patch_embeddings.projection.", "vision_model.patch.")
        .replace("vision_model.embeddings.position_embeddings", "vision_model.position")
        .replace("vision_model.embeddings.layernorm.", "vision_model.input_layernorm.")
        .replace("vision_model.layernorm.", "vision_model.final_layernorm.")
        .replace(".assign.proj.", ".assign.out.")
    )


def normalize_checkpoint_state(state_dict, key_fn=checkpoint_key):
    result = {}
    for key, value in state_dict.items():
        if key.endswith(".embeddings.position_ids"):
            continue
        owner = key_fn(key)
        if owner in result:
            raise ValueError(f"Multiple GroupViT weights resolve to {owner!r}")
        result[owner] = value
    return result


def text_checkpoint_key(name):
    return clip_key(name.removeprefix("text_model."))
