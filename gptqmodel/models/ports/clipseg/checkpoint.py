# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

_NAMES = {
    "q_proj": "q", "k_proj": "k", "v_proj": "v", "out_proj": "out",
    "fc1": "up", "fc2": "down", "final_layer_norm": "final_layernorm", "post_layernorm": "final_layernorm",
}


def checkpoint_key(name):
    owner, _, tail = name.rpartition(".")
    prefix, _, field = owner.rpartition(".")
    if field in {"layer_norm1", "layer_norm2"}:
        norms = ("post_attn_layernorm", "final_layernorm") if name.startswith("decoder.") else (
            "input_layernorm", "post_attn_layernorm"
        )
        return f"{prefix}.{norms[int(field[-1]) - 1]}.{tail}"
    if field in _NAMES:
        return ".".join(filter(None, (prefix, _NAMES[field], tail)))
    return name


def vision_checkpoint_key(name):
    return checkpoint_key(name.removeprefix("clip.vision_model.").removeprefix("vision_model."))


def text_checkpoint_key(name):
    return checkpoint_key(name.removeprefix("clip.text_model.").removeprefix("text_model."))
