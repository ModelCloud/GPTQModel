# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Adapt Audio Flamingo 3's released and nested tensor namespaces."""

from gptqmodel_torch.attention_keys import canonicalize_attention_key
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, canonicalize_container_key


def checkpoint_key(name):
    if name.startswith("language_model.model."):
        name = "model.language_model." + name.removeprefix("language_model.model.")
    elif name == "language_model.lm_head.weight":
        return "lm_head.weight"
    elif name.startswith(("audio_tower.", "multi_modal_projector.")):
        name = "model." + name
    if name.startswith("model.multi_modal_projector."):
        name = name.replace(".linear_1.", ".input_projection.").replace(".linear_2.", ".output_projection.")
    return canonicalize_checkpoint_leaf(canonicalize_attention_key(canonicalize_container_key(name)))
