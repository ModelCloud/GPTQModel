# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..depth_anything.checkpoint import checkpoint_key as backbone_key


def checkpoint_key(name):
    name = name.removeprefix("dinov2.")
    if name == "embeddings.register_tokens":
        return "embedder.register_embedding"
    return backbone_key("backbone." + name).removeprefix("backbone.")


def normalize_checkpoint_state(state):
    normalized = {}
    for name, tensor in state.items():
        owner = checkpoint_key(name)
        if owner in normalized:
            raise ValueError(f"Multiple DINOv2 tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized
