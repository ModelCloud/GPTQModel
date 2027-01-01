# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

_NAMES = {
    "pre_layernorm": "pre_layrnorm", "post_layernorm": "final_layernorm", "final_layer_norm": "final_layernorm",
    "layer_norm1": "input_layernorm", "layer_norm2": "post_attn_layernorm",
    "q_proj": "q", "k_proj": "k", "v_proj": "v", "out_proj": "out", "fc1": "up", "fc2": "down",
}


def checkpoint_key(name):
    head, _, tail = name.partition(".")
    if head in {"box_head", "objectness_head"}:
        layer, _, leaf = tail.partition(".")
        if layer in {"dense0", "dense1", "dense2"}:
            return f"{head}.layers.{layer[-1]}.{leaf}"
    return ".".join(_NAMES.get(part, part) for part in name.split("."))


def normalize_checkpoint_state(state_dict, key_fn=checkpoint_key):
    result = {}
    for key, value in state_dict.items():
        if key.endswith(".embeddings.position_ids"):
            continue
        owner = key_fn(key)
        if owner in result:
            raise ValueError(f"Multiple OWL weights resolve to {owner!r}")
        result[owner] = value
    return result


def encoder_checkpoint_key(name):
    return checkpoint_key(name.removeprefix("owlvit."))
