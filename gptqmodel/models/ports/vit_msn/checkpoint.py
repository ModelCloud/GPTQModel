# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.checkpoint import checkpoint_key as backbone_key


def checkpoint_key(name):
    return backbone_key("vit." + name).removeprefix("vit.")


def normalize_checkpoint_state(state):
    normalized = {}
    for name, tensor in state.items():
        owner = checkpoint_key(name)
        if owner in normalized:
            raise ValueError(f"Multiple image encoder tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized


def classifier_key(name):
    # Saved MSN classifiers can omit the vit prefix on legacy encoder blocks only.
    if name.startswith("encoder.layer."):
        name = "vit." + name
    return backbone_key(name)
