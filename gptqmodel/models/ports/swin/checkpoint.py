# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..donut.checkpoint import checkpoint_key as window_key


def checkpoint_key(name):
    if name.startswith(("layernorm.", "embeddings.", "encoder.layers.")):
        name = "swin." + name
    if name.startswith("swin.layernorm."):
        return "final_layernorm." + name.removeprefix("swin.layernorm.")
    if name.startswith("swin."):
        return window_key("encoder." + name.removeprefix("swin."))
    return name


def normalize_checkpoint_state(state, key_fn=checkpoint_key):
    normalized = {}
    for source, value in state.items():
        owner = key_fn(source)
        if owner in normalized:
            raise ValueError(f"Multiple Swin tensors resolve to {owner!r}")
        normalized[owner] = value
    return normalized
