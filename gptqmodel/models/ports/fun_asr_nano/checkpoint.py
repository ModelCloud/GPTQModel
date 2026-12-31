# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map published Fun-ASR-Nano tensor names to the runtime projections."""

_ALIASES = {
    "post_attention_layernorm": "post_attn_layernorm",
    "embed_tokens": "token_embedding", "q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "out",
    "gate_proj": "gate", "up_proj": "up", "down_proj": "down", "fc1": "up", "fc2": "down",
    "linear_1": "up", "linear_2": "down",
}


def checkpoint_key(key):
    key = key.replace(".self_attn.fsmn.conv.", ".self_attn.memory.")
    return ".".join(_ALIASES.get(part, part) for part in key.split("."))



def normalize_checkpoint(state_dict):
    tensors = {}
    for name, tensor in state_dict.items():
        key = checkpoint_key(name)
        if key in tensors:
            raise ValueError(f"Multiple Fun-ASR-Nano tensors map to {key!r}")
        tensors[key] = tensor
    return tensors
