# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..beit.checkpoint import checkpoint_key as beit_key


def checkpoint_key(name):
    prefix = "data2vec_vision."
    if name == "encoder.relative_position_bias.relative_position_bias_table":
        return "position_bias.relative_position_bias"
    if name == "encoder.relative_position_bias.relative_position_index":
        return "position_bias.relative_position_index"
    if not name.startswith(prefix):
        return beit_key("beit." + name).removeprefix("beit.")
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
