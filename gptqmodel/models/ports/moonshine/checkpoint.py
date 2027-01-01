# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate published Moonshine tensor paths without changing row order."""


def checkpoint_key(name):
    if name == "proj_out.weight":
        return "lm_head.weight"
    if name.startswith("model.encoder.layer_norm."):
        return "model.encoder.final_layernorm." + name.removeprefix("model.encoder.layer_norm.")
    if name.startswith("model.decoder.norm."):
        return "model.decoder.final_layernorm." + name.removeprefix("model.decoder.norm.")
    names = {
        "embed_tokens": "token_embedding", "q_proj": "q", "k_proj": "k", "v_proj": "v",
        "o_proj": "out", "fc1": "up", "fc2": "down",
        "post_attention_layernorm": "post_attn_layernorm",
    }
    if name.startswith("model.decoder.layers."):
        names.update(fc1="fused_gate_up", encoder_attn="cross_attn", post_attn_layernorm="cross_attn_layer_norm",
                     post_attention_layernorm="cross_attn_layer_norm",
                     final_layernorm="pre_mlp_layernorm")
    return ".".join(names.get(part, part) for part in name.split("."))
