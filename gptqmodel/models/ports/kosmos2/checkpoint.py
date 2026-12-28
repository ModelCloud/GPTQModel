# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve the released Kosmos-2 keys at checkpoint ingress."""


_NAMES = {
    "q_proj": "q", "k_proj": "k", "v_proj": "v", "out_proj": "out",
    "embed_tokens": "token_embedding", "ffn": "mlp", "fc1": "up", "fc2": "down",
    "layer_norm1": "input_layernorm", "layer_norm2": "post_attention_layernorm",
    "post_layernorm": "final_layernorm", "layer_norm": "final_layernorm",
    "self_attn_layer_norm": "input_layernorm", "inner_attn_ln": "context_layernorm",
    "ffn_layernorm": "activation_layernorm", "final_layer_norm": "pre_mlp_layernorm",
    "x_attn": "cross_attn", "latent_query": "query_embeddings",
}


def checkpoint_key(name):
    for source, destination in (
        ("vision_model.model.", "vision_model."),
        ("text_model.model.", "text_model."),
        ("text_model.lm_head.", "lm_head."),
        ("image_to_text_projection.dense.", "image_to_text_projection.input_projection."),
    ):
        if name.startswith(source):
            name = destination + name.removeprefix(source)
            break
    return ".".join(_NAMES.get(part, part) for part in name.split("."))
