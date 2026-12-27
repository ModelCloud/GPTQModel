# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate released Wav2Vec2 convolution, attention, and weight norm keys."""


_OWNERS = {
    "feature_extractor": "feature_encoder",
    "conv_layers": "layers",
    "pos_conv_embed": "position_embedding",
    "attention": "self_attn",
    "feed_forward": "mlp",
    "intermediate_dense": "up",
    "output_dense": "down",
    "q_proj": "q",
    "k_proj": "k",
    "v_proj": "v",
    "out_proj": "out",
    "final_layer_norm": "final_layernorm",
}


def checkpoint_key(name):
    if name == "wav2vec2.masked_spec_embed":
        return "wav2vec2.mask_embedding.weight"
    if name.endswith(".conv.weight_g"):
        name = name.removesuffix("weight_g") + "parametrizations.weight.original0"
    elif name.endswith(".conv.weight_v"):
        name = name.removesuffix("weight_v") + "parametrizations.weight.original1"
    parts = name.split(".")
    if "layer_norm" in parts:
        index = parts.index("layer_norm")
        parts[index] = "self_attn_layer_norm" if parts[:3] == ["wav2vec2", "encoder", "layers"] else "layernorm"
    return ".".join(_OWNERS.get(part, part) for part in parts)
