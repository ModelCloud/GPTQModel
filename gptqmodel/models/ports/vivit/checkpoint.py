# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..vit.checkpoint import checkpoint_key as vit_key


def checkpoint_key(name):
    if name.startswith(("embeddings.", "layers.", "encoder.layer.", "layernorm.")):
        name = "vivit." + name
    if name.startswith("vivit."):
        path = name.removeprefix("vivit.")
        return "vivit." + vit_key("vit." + path).removeprefix("vit.")
    return name


def normalize_checkpoint_state(state):
    normalized = {}
    for source, tensor in state.items():
        owner = checkpoint_key(source)
        if owner in normalized:
            raise ValueError(f"Multiple ViViT tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized
