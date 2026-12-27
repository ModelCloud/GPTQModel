# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map Marian's released leaves while retaining separate embedding owners."""

_ALIASES = {
    "embed_tokens": "token_embedding",
    "embed_positions": "position_embedding",
    "encoder_attn": "cross_attn",
    "encoder_attn_layer_norm": "cross_attn_layer_norm",
    "final_layer_norm": "final_layernorm",
    "q_proj": "q",
    "k_proj": "k",
    "v_proj": "v",
    "out_proj": "out",
}


def checkpoint_key(name):
    name = name.replace(".fc1.", ".mlp.up.").replace(".fc2.", ".mlp.down.")
    return ".".join(_ALIASES.get(part, part) for part in name.split("."))
