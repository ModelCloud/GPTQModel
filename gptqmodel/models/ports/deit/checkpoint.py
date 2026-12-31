# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.checkpoint import checkpoint_key as vit_key


def checkpoint_key(name):
    if name == "deit.embeddings.distillation_token":
        return "deit.embedder.distillation_embedding"
    if name.startswith("deit."):
        return "deit." + vit_key("vit." + name.removeprefix("deit.")).removeprefix("vit.")
    return name


def feature_key(name):
    return checkpoint_key("deit." + name.removeprefix("deit.")).removeprefix("deit.")


def normalize_checkpoint_state(state_dict, *, key_fn=checkpoint_key):
    result = {}
    for source, value in state_dict.items():
        owner = key_fn(source)
        if owner in result:
            raise ValueError(f"Multiple DeiT weights resolve to {owner!r}")
        result[owner] = value
    return result
