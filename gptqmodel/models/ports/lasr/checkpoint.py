# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate the released LASR tensor paths into native owners."""

_LAYER_OWNERS = {
    "feed_forward1.linear1": "mlp_before.up",
    "feed_forward1.linear2": "mlp_before.down",
    "feed_forward2.linear1": "mlp.up",
    "feed_forward2.linear2": "mlp.down",
    "self_attn.q_proj": "self_attn.q",
    "self_attn.k_proj": "self_attn.k",
    "self_attn.v_proj": "self_attn.v",
    "self_attn.o_proj": "self_attn.out",
    "conv.pointwise_conv1": "conv.up_conv",
    "conv.depthwise_conv": "conv.depth_conv",
    "conv.pointwise_conv2": "conv.down_conv",
    "conv.norm": "conv.batchnorm",
    "norm_feed_forward1": "mlp_before_layernorm",
    "norm_self_att": "self_attn_layer_norm",
    "norm_conv": "conv_layernorm",
    "norm_feed_forward2": "mlp_layernorm",
    "norm_out": "final_layernorm",
}

_TOP_OWNERS = {
    "encoder.subsampler.dense_0": "encoder.subsampler.input_projection",
    "encoder.subsampler.conv_0": "encoder.subsampler.conv_in",
    "encoder.subsampler.conv_1": "encoder.subsampler.conv_out",
    "encoder.subsampler.dense_1": "encoder.subsampler.output_projection",
    "encoder.out_norm": "encoder.final_layernorm",
    "ctc_head": "lm_head",
}


def checkpoint_key(name):
    owner, separator, leaf = name.rpartition(".")
    if owner.startswith("encoder.layers."):
        _, _, index, layer_owner = owner.split(".", 3)
        owner = f"encoder.layers.{index}.{_LAYER_OWNERS.get(layer_owner, layer_owner)}"
    else:
        owner = _TOP_OWNERS.get(owner, owner)
    return owner + separator + leaf
