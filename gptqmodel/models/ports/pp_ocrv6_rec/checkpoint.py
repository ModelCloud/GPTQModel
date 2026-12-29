# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate the released PP-LCNetV4 and recognition head tensor owners."""

from ..pp_ocrv5_mobile_rec.checkpoint import checkpoint_key as svtr_checkpoint_key


_BACKBONE = "model.backbone.encoder."
_STEM = {
    "stem1": "entry",
    "stem2a": "branch_reduce",
    "stem2b": "branch_expand",
    "stem3": "merge",
    "stem4": "out",
    "conv1": "first",
    "conv2": "second",
}
_STAGE = {
    "token_conv": "depthwise",
    "channel_conv1": "up",
    "channel_conv2": "down",
    "token_squeeze_excitation": "squeeze",
}
_TINY_HEAD = {
    "conv1": "encoder.conv_block.0.conv",
    "norm1": "encoder.conv_block.0.norm",
    "conv2": "encoder.conv_block.1.conv",
    "norm2": "encoder.conv_block.1.norm",
    "fc1": "encoder.layers.0.projection",
    "fc2": "ctc_head",
}


def _conv_path(name):
    owner, _, leaf = name.partition(".")
    owner = {"convolution": "conv", "normalization": "norm", "lab": "activation_affine"}.get(owner, owner)
    return f"{owner}.{leaf}" if leaf else owner


def checkpoint_key(name):
    if name.startswith(_BACKBONE + "convolution."):
        component, _, leaf = name.removeprefix(_BACKBONE + "convolution.").partition(".")
        return f"feature_extractor.stem.{_STEM[component]}.{_conv_path(leaf)}"
    if name.startswith(_BACKBONE + "blocks."):
        stage, _, path = name.removeprefix(_BACKBONE + "blocks.").partition(".blocks.")
        block, component, leaf = path.split(".", 2)
        leaf = leaf.replace("convolutions.0.", "reduce.").replace("convolutions.2.", "expand.")
        return f"feature_extractor.stages.{stage}.{block}.{_STAGE[component]}.{_conv_path(leaf)}"
    if name.startswith("head."):
        component, _, leaf = name.removeprefix("head.").partition(".")
        if component in _TINY_HEAD:
            return f"{_TINY_HEAD[component]}.{leaf}"
        return svtr_checkpoint_key(name)
    return name
