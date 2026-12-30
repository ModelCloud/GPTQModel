# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released FastConformer ownership translated at checkpoint ingress."""

from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


_ENCODER_LAYER_OWNERS = {
    "feed_forward1.linear1": "mlp_before.up",
    "feed_forward1.linear2": "mlp_before.down",
    "feed_forward2.linear1": "mlp.up",
    "feed_forward2.linear2": "mlp.down",
    "norm_feed_forward1": "mlp_before_layernorm",
    "norm_self_att": "self_attn_layer_norm",
    "norm_conv": "conv_layernorm",
    "norm_feed_forward2": "mlp_layernorm",
    "norm_out": "final_layernorm",
    "conv.pointwise_conv1": "conv.up_conv",
    "conv.depthwise_conv": "conv.depth_conv",
    "conv.pointwise_conv2": "conv.down_conv",
}


def checkpoint_key_for_load(key):
    owner, separator, leaf = key.rpartition(".")
    if owner.startswith("encoder.layers."):
        _, _, index, layer_owner = owner.split(".", 3)
        owner = f"encoder.layers.{index}.{_ENCODER_LAYER_OWNERS.get(layer_owner, layer_owner)}"
    elif owner == "encoder.subsampling.linear":
        owner = "encoder.subsampling.projection"
    return canonicalize_checkpoint_key(owner + separator + leaf)
