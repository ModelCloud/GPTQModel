# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


def checkpoint_key(name):
    if name.startswith("transformer_layers."):
        name = "encoder.layers." + name.removeprefix("transformer_layers.")
        for src, dst in (
            ("self_attention", "self_attn"),
            ("cross_attention", "cross_attn"),
            ("q_proj", "q"),
            ("k_proj", "k"),
            ("v_proj", "v"),
            ("o_proj", "out"),
            ("fc1", "up"),
            ("fc2", "down"),
            ("layer_norm", "layernorm"),
            ("self_mlp", "mlp"),
        ):
            name = name.replace(f".{src}.", f".{dst}.")
    return name


def normalize_checkpoint_state(state_dict):
    result = {}
    for source, value in state_dict.items():
        owner = checkpoint_key(source)
        if owner in result:
            raise ValueError(f"Multiple LightGlue weights resolve to {owner!r}")
        result[owner] = value
    return result
