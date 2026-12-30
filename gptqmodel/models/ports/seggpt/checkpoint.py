# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    name = name.removeprefix("model.")
    for a, b in (
        ("attention.qkv", "self_attn.fused_qkv"),
        ("attention.proj", "self_attn.out"),
        ("attention.", "self_attn."),
        ("layernorm_before.", "input_layernorm."),
        ("layernorm_after.", "post_attn_layernorm."),
        ("mlp.lin1.", "mlp.up."),
        ("mlp.lin2.", "mlp.down."),
    ):
        name = name.replace(a, b)
    return name


def normalize_checkpoint_state(state_dict):
    result = {}
    for source, value in state_dict.items():
        owner = checkpoint_key(source)
        if owner in result:
            raise ValueError(f"Multiple SegGPT weights resolve to {owner!r}")
        result[owner] = value
    return result
