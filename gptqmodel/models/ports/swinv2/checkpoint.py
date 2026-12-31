# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..swin.checkpoint import checkpoint_key as swin_key


def checkpoint_key(name):
    if name.startswith("swinv2."):
        name = name.removeprefix("swinv2.")
    elif not name.startswith(("embeddings.", "layernorm.", "encoder.layers.")):
        return name
    name = swin_key(name)
    return (name.replace(".input_layernorm.", ".post_self_attn_layernorm.")
            .replace(".pre_mlp_layernorm.", ".post_feedforward_layernorm.")
            .replace(".self_attn.position_bias.0.", ".self_attn.position_bias.up.")
            .replace(".self_attn.position_bias.2.", ".self_attn.position_bias.down."))
