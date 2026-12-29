# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.checkpoint import checkpoint_key as vit_key


def checkpoint_key(name):
    if name.startswith("backbone."):
        return vit_key("vit." + name.removeprefix("backbone."))
    return name


def normalize_checkpoint_state(state_dict):
    result = {}
    for key, value in state_dict.items():
        owner = checkpoint_key(key)
        if owner in result:
            raise ValueError(f"Multiple ViTPose weights resolve to {owner!r}")
        result[owner] = value
    return result
