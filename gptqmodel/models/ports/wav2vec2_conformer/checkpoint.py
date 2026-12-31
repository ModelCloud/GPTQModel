# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate released Conformer checkpoint owners into package model paths."""

from ..wav2vec2.checkpoint import checkpoint_key as acoustic_checkpoint_key
from ..wav2vec2.checkpoint import encoder_checkpoint_key as acoustic_encoder_checkpoint_key


_NAMES = {
    "embed_positions": "rotary_emb",
    "ffn1_layer_norm": "mlp_before_layernorm",
    "ffn1": "mlp_before",
    "ffn2_layer_norm": "mlp_layernorm",
    "ffn2": "mlp",
    "linear_q": "q",
    "linear_k": "k",
    "linear_v": "v",
    "linear_out": "out",
    "linear_pos": "relative_k_proj",
    "pos_bias_u": "bias_u",
    "pos_bias_v": "bias_v",
    "conv_module": "conv",
    "pointwise_conv1": "up_conv",
    "depthwise_conv": "depth_conv",
    "batch_norm": "batchnorm",
    "pointwise_conv2": "down_conv",
}


def checkpoint_key(name):
    # This norm belongs to the convolution branch, not the block attention.
    name = name.replace(".conv_module.layer_norm.", ".conv_module.layernorm.")
    return ".".join(_NAMES.get(part, part) for part in acoustic_checkpoint_key(name).split("."))


def encoder_checkpoint_key(name):
    return acoustic_encoder_checkpoint_key(name, prefix="wav2vec2_conformer", normalize=checkpoint_key)
