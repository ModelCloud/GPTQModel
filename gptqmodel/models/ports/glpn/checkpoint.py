# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..segformer.checkpoint import checkpoint_key as spatial_key


def checkpoint_key(name):
    if name.startswith("encoder."):
        return spatial_key(name)
    if name.startswith("glpn.encoder."):
        return spatial_key("segformer.encoder." + name.removeprefix("glpn.encoder."))
    if name.startswith("head.head."):
        return "depth_head." + name.removeprefix("head.head.")
    if name.startswith("decoder.stages."):
        return (name.replace(".convolution.", ".projection.")
                .replace(".fusion.convolutional_layer1.", ".fusion.0.")
                .replace(".fusion.convolutional_layer2.", ".fusion.1.")
                .replace(".fusion.convolutional_layer3.", ".fusion.2."))
    return name


def normalize_checkpoint_state(state_dict):
    normalized = {}
    for name, tensor in state_dict.items():
        owner = checkpoint_key(name)
        if owner in normalized:
            raise ValueError(f"Multiple GLPN tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized
