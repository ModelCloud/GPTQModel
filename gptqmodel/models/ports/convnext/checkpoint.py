# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from .configuration import TINY_DEPTHS


def checkpoint_key(name):
    # The first residual block of each new stage owns its resolution change.
    if name.startswith("convnext.encoder.stages."):
        stage, _, tail = name.removeprefix("convnext.encoder.stages.").partition(".")
        offset = sum(TINY_DEPTHS[:int(stage)])
        if tail.startswith("layers."):
            index, _, tail = tail.removeprefix("layers.").partition(".")
            offset += int(index)
        tail = tail.replace("pwconv1.", "mlp.up.").replace("pwconv2.", "mlp.down.")
        return f"encoder.layers.{offset}.{tail}"
    return name.removeprefix("convnext.")


def normalize_checkpoint_state(state_dict):
    result = {}
    for source, value in state_dict.items():
        owner = checkpoint_key(source)
        if owner in result:
            raise ValueError(f"Multiple ConvNeXt weights resolve to {owner!r}")
        result[owner] = value
    return result
