# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate released waveform and speaker checkpoint keys."""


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
    if name in {"feature_extractor.weight", "feature_extractor.bias"}:
        return "embedding_projection." + name.rsplit(".", 1)[1]
    prefix = name.partition(".")[0]
    if name == f"{prefix}.masked_spec_embed":
        return f"{prefix}.mask_embedding.weight"
    if name.endswith(".conv.weight_g"):
        name = name.removesuffix("weight_g") + "parametrizations.weight.original0"
    elif name.endswith(".conv.weight_v"):
        name = name.removesuffix("weight_v") + "parametrizations.weight.original1"
    parts = name.split(".")
    if "layer_norm" in parts:
        index = parts.index("layer_norm")
        parts[index] = "self_attn_layer_norm" if parts[1:3] == ["encoder", "layers"] else "layernorm"
    return ".".join(_OWNERS.get(part, part) for part in parts)


def encoder_checkpoint_key(name, prefix="wav2vec2", normalize=checkpoint_key):
    """Normalize bare and task-prefixed encoder weights through the same family mapping."""
    root = prefix + "."
    return normalize(root + name.removeprefix(root)).removeprefix(root)
