# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map published Fairseq VITS text and weight-normalization owners."""

_TEXT_RENAMES = {
    "embed_tokens": "token_embedding",
    "project": "prior_projection",
    "attention": "self_attn",
    "q_proj": "q",
    "k_proj": "k",
    "v_proj": "v",
    "out_proj": "out",
    "emb_rel_k": "relative.keys",
    "emb_rel_v": "relative.values",
    "layer_norm": "self_attn_layer_norm",
    "final_layer_norm": "final_layernorm",
    "feed_forward": "mlp",
    "conv_1": "up",
    "conv_2": "down",
}


def checkpoint_key(name):
    if name.startswith("text_encoder."):
        return ".".join(_TEXT_RENAMES.get(piece, piece) for piece in name.split("."))
    if name.endswith(".weight_g"):
        return name.removesuffix("weight_g") + "parametrizations.weight.original0"
    if name.endswith(".weight_v"):
        return name.removesuffix("weight_v") + "parametrizations.weight.original1"
    return name


def normalize_checkpoint_state(state_dict):
    normalized = {}
    for source, tensor in state_dict.items():
        owner = checkpoint_key(source)
        if owner in normalized:
            raise ValueError(f"Multiple VITS checkpoint tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized
