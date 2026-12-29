# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..beit.checkpoint import checkpoint_key as beit_key


def checkpoint_key(name):
    prefix = "data2vec_vision."
    if not name.startswith(prefix):
        return name
    key = beit_key("beit." + name.removeprefix(prefix))
    return prefix + key.removeprefix("beit.")


def normalize_checkpoint_state(state_dict):
    result = {}
    for source, value in state_dict.items():
        owner = checkpoint_key(source)
        if owner in result:
            raise ValueError(f"Multiple Data2Vec Vision weights resolve to {owner!r}")
        result[owner] = value
    return result
