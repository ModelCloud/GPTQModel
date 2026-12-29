# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..convnext.checkpoint import checkpoint_key as convnext_key


def checkpoint_key(name):
    if name.startswith("backbone."):
        return "backbone." + convnext_key(name.removeprefix("backbone."))
    return name


def normalize_checkpoint_state(state):
    result = {}
    for key, value in state.items():
        owner = checkpoint_key(key)
        if owner in result:
            raise ValueError(f"Duplicate UperNet owner {owner}")
        result[owner] = value
    return result
