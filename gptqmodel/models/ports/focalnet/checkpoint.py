# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from .configuration import TINY_DEPTHS


def checkpoint_key(name):
    name = name.removeprefix("focalnet.")
    if name.startswith("embeddings.patch_embeddings."):
        return name.replace("embeddings.patch_embeddings.", "embeddings.")
    if not name.startswith("encoder.stages."):
        return name
    stage, _, path = name.removeprefix("encoder.stages.").partition(".")
    start = sum(TINY_DEPTHS[:int(stage)])
    if path.startswith("layers."):
        index, _, path = path.removeprefix("layers.").partition(".")
        owner = start + int(index)
        path = path.replace("mlp.fc1.", "mlp.up.").replace("mlp.fc2.", "mlp.down.")
    else:
        # Each stage emits the feature map after its resolution change.
        owner = start + TINY_DEPTHS[int(stage)] - 1
    return f"encoder.layers.{owner}.{path}"


def normalize_checkpoint_state(state):
    result = {}
    for name, value in state.items():
        owner = checkpoint_key(name)
        if owner in result:
            raise ValueError(f"Duplicate FocalNet tensor {owner}")
        result[owner] = value
    return result
