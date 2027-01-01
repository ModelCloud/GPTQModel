# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate the Wav2Vec2-BERT acoustic checkpoint owners at ingress."""

from ..wav2vec2_conformer.checkpoint import checkpoint_key as conformer_key


def checkpoint_key(name):
    if not name.startswith("wav2vec2_bert."):
        return conformer_key(name) if name in {"feature_extractor.weight", "feature_extractor.bias"} else name
    name = name.replace(".adapter.", ".subsampler.")
    name = name.replace(".subsampler.proj.", ".subsampler.projection.")
    name = name.replace(".subsampler.proj_layer_norm.", ".subsampler.projection_layernorm.")
    name = name.replace(".ffn_layer_norm.", ".pre_mlp_layernorm.")
    name = name.replace(".intermediate_ffn.", ".mlp.").replace(".ffn.", ".mlp.")
    name = name.replace(".depthwise_layer_norm.", ".depth_layernorm.")
    name = name.replace(".self_attn.distance_embedding.", ".self_attn.relative_key_embedding.")
    return conformer_key(name)
