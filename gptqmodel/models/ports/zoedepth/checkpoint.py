# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..beit.checkpoint import checkpoint_key as beit_key
from ..dpt.checkpoint import checkpoint_key as dpt_key


def checkpoint_key(name):
    if name.startswith("backbone."):
        return "backbone." + beit_key("beit." + name.removeprefix("backbone.")).removeprefix("beit.")
    return dpt_key(name)


def normalize_checkpoint_state(state):
    result = {}
    for key, value in state.items():
        owner = checkpoint_key(key)
        if owner in result:
            raise ValueError(f"Duplicate ZoeDepth owner {owner}")
        result[owner] = value
    return result
