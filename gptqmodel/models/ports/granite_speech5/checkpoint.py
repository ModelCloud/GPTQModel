# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve public Granite Speech 5 tensor paths at checkpoint boundaries."""

_LAYER_OWNERS = {
    "conv.depthwise_conv": "conv.depth_conv",
    "conv.norm": "conv.batchnorm",
    "conv.pointwise_lin1": "conv.up",
    "conv.pointwise_lin2": "conv.down",
    "feed_forward1.linear1": "mlp_before.up",
    "feed_forward1.linear2": "mlp_before.down",
    "feed_forward2.linear1": "mlp.up",
    "feed_forward2.linear2": "mlp.down",
    "norm_conv": "conv_layernorm",
    "norm_feed_forward1": "mlp_before_layernorm",
    "norm_feed_forward2": "mlp_layernorm",
    "norm_out": "final_layernorm",
    "norm_self_att": "self_attn_layer_norm",
    "self_attn.k_proj": "self_attn.k",
    "self_attn.o_proj": "self_attn.out",
    "self_attn.q_proj": "self_attn.q",
    "self_attn.rel_pos_emb": "self_attn.relative_key_embedding",
    "self_attn.v_proj": "self_attn.v",
}


def checkpoint_key(name):
    if name.startswith("ctc_head."):
        return "lm_head." + name.removeprefix("ctc_head.")
    prefix = "encoder." if name.startswith("encoder.") else ""
    local = name.removeprefix(prefix)
    if local.startswith("input_linear."):
        return prefix + "input_projection." + local.removeprefix("input_linear.")
    if not local.startswith("layers."):
        return name
    _, index, tail = local.split(".", 2)
    owner, slot = tail.rsplit(".", 1)
    return f"{prefix}layers.{index}.{_LAYER_OWNERS.get(owner, owner)}.{slot}"


def conditioning_owner(config):
    return f"layers.{config.conditioning_layer}.self_conditioning"


def normalize_checkpoint(state_dict, config):
    normalized = {}
    for source, value in state_dict.items():
        target = checkpoint_key(source)
        prefix = "encoder." if target.startswith("encoder.") else ""
        local = target.removeprefix(prefix)
        owner, _, leaf = local.rpartition(".")
        if owner in ("out", "out_mid"):
            slot = "ctc_head" if owner == "out" else "feedback"
            target = f"{prefix}{conditioning_owner(config)}.{slot}.{leaf}"
        if target in normalized:
            raise ValueError(f"Multiple Granite Speech 5 tensors resolve to {target!r}")
        normalized[target] = value
    return normalized
