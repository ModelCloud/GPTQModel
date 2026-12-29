# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.checkpoint import checkpoint_key as vit_key


def checkpoint_key(name):
    name = name.removeprefix("mobilevit.").replace("encoder.layer.", "stages.")
    if ".transformer.layer." in name:
        stage, layer = name.split(".transformer.layer.")
        return stage + "." + vit_key("vit.encoder.layer." + layer).removeprefix("vit.")
    return name.replace(".layer.", ".").replace(".convolution.", ".0.").replace(".normalization.", ".1.")


def normalize_checkpoint_state(state):
    result = {}
    for name, value in state.items():
        owner = checkpoint_key(name)
        if owner in result:
            raise ValueError(f"Duplicate MobileViT tensor {owner}")
        result[owner] = value
    return result
