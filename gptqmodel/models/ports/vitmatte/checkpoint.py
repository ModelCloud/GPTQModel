# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    if name.startswith("backbone."):
        name = name.removeprefix("backbone.").replace("encoder.layer.", "encoder.layers.")
        if ".residual." not in name:
            for old, new in (
                ("attention.qkv", "self_attn.fused_qkv"),
                ("attention.proj", "self_attn.out"),
                ("attention.", "self_attn."),
                ("norm1.", "input_layernorm."),
                ("norm2.", "post_attn_layernorm."),
                ("mlp.fc1.", "mlp.up."),
                ("mlp.fc2.", "mlp.down."),
            ):
                name = name.replace(old, new)
    return (
        name.replace("decoder.convstream.convs.", "decoder.convstream.")
        .replace("decoder.matting_head.matting_convs.", "decoder.matting_head.")
        .replace(".conv.conv.", ".conv.")
        .replace(".conv.batch_norm.", ".batch_norm.")
    )


def normalize_checkpoint_state(state_dict):
    result = {}
    for source, value in state_dict.items():
        owner = checkpoint_key(source)
        if owner in result:
            raise ValueError(f"Multiple ViTMatte weights resolve to {owner!r}")
        result[owner] = value
    return result
