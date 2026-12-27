# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve the released convolution, projection and layer normalization names."""


def checkpoint_key(name):
    if name == "proj_out.weight":
        return "lm_head.weight"
    if name.startswith("model.encoder.conv.conv_layers."):
        return "model.encoder.subsampler.layers." + name.removeprefix("model.encoder.conv.conv_layers.")
    return fairseq_text_checkpoint_key(name)


def fairseq_text_checkpoint_key(name):
    name = name.replace(".fc1.", ".mlp.up.").replace(".fc2.", ".mlp.down.")
    aliases = {
        "q_proj": "q", "k_proj": "k", "v_proj": "v", "out_proj": "out",
        "embed_tokens": "token_embedding", "encoder_attn": "cross_attn",
        "self_attn_layer_norm": "input_layernorm", "encoder_attn_layer_norm": "cross_attn_layer_norm",
        "layer_norm": "final_layernorm", "final_layer_norm": "pre_mlp_layernorm",
    }
    return ".".join(aliases.get(part, part) for part in name.split("."))
