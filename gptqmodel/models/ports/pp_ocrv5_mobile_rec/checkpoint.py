# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate released PaddlePaddle tensor owners to native PP-OCRv5 paths."""

_BACKBONE = "model.backbone.encoder."
_COMPONENTS = {
    "depthwise_convolution": "depthwise",
    "pointwise_convolution": "pointwise",
    "conv_symmetric": "branches",
    "conv_small_symmetric": "pointwise",
}
_LAYER_OWNERS = {
    "layer_norm1": "input_layernorm",
    "layer_norm2": "pre_mlp_layernorm",
    "self_attn.qkv": "self_attn.fused_qkv",
    "self_attn.projection": "self_attn.out",
    "mlp.fc1": "mlp.up",
    "mlp.fc2": "mlp.down",
}


def _backbone_path(name):
    name = name.replace("act.lab.", "activation_affine.").replace(".lab.", ".affine.")
    name = name.replace("squeeze_excitation_module.convolutions.0", "squeeze.reduce")
    name = name.replace("squeeze_excitation_module.convolutions.2", "squeeze.expand")
    if name.startswith("convolution."):
        name = "stem." + name.removeprefix("convolution.")
    elif name.startswith("blocks."):
        name = "stages." + name.removeprefix("blocks.").replace(".layers.", ".", 1)
    return "feature_extractor." + ".".join(
        _COMPONENTS.get(part, {"convolution": "conv", "normalization": "norm"}.get(part, part))
        for part in name.split(".")
    )


def checkpoint_key(name):
    if name.startswith(_BACKBONE):
        return _backbone_path(name.removeprefix(_BACKBONE))
    if name.startswith("head.head."):
        return "ctc_head." + name.removeprefix("head.head.")
    if name.startswith("head.encoder.svtr_block."):
        index, _, tail = name.removeprefix("head.encoder.svtr_block.").partition(".")
        owner, _, leaf = tail.rpartition(".")
        return f"encoder.layers.{index}.{_LAYER_OWNERS.get(owner, owner)}.{leaf}"
    if name.startswith("head.encoder."):
        tail = name.removeprefix("head.encoder.").replace(".convolution.", ".conv.").replace(".normalization.", ".norm.")
        if tail.startswith("norm."):
            tail = "layernorm." + tail.removeprefix("norm.")
        return "encoder." + tail
    return name
