# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..convnext.checkpoint import checkpoint_key as convnext_key


def checkpoint_key(name):
    path = name.removeprefix("model.")
    if path.startswith("layer_norm."):
        return "layernorm." + path.removeprefix("layer_norm.")
    if not path.startswith("stages."):
        return name
    # DINOv3 stores the patch stem inside the first stage.
    if path.startswith("stages.0.downsample_layers."):
        slot, _, leaf = path.removeprefix("stages.0.downsample_layers.").partition(".")
        stem = {"0": "patch_embeddings", "1": "layernorm"}[slot]
        return f"embeddings.{stem}.{leaf}"
    path = path.replace(".downsample_layers.", ".downsampling_layer.")
    path = path.replace(".pointwise_conv", ".pwconv").replace(".depthwise_conv.", ".dwconv.")
    path = path.replace(".layer_norm.", ".layernorm.").replace(".gamma", ".layer_scale_parameter")
    return convnext_key("convnext.encoder." + path)


def normalize_checkpoint_state(state):
    result = {}
    for key, tensor in state.items():
        owner = checkpoint_key(key)
        if owner in result:
            raise ValueError(f"Multiple DINOv3 ConvNeXt tensors resolve to {owner!r}")
        result[owner] = tensor
    return result
