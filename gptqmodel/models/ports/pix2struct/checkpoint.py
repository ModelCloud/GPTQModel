# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate release-specific layer wrappers into registered native owners."""


_EMBEDDINGS = {
    "row_embedder": "row_embedding",
    "column_embedder": "column_embedding",
    "patch_projection": "proj",
}
_ATTENTION = {"query": "q", "key": "k", "value": "v", "output": "out"}
_MLP = {"wi_0": "gate", "wi_1": "up", "wo": "down"}
_DECODER_NORMS = {
    "self_attention": "input_layernorm",
    "encoder_decoder_attention": "cross_attn_layer_norm",
    "mlp": "pre_mlp_layernorm",
}


def checkpoint_key(name):
    parts = name.split(".")
    match parts:
        case ["encoder", "embeddings", slot, *state] if slot in _EMBEDDINGS:
            return ".".join(("encoder", "patch_embedding", _EMBEDDINGS[slot], *state))
        case ["encoder", "layernorm", *state]:
            return ".".join(("encoder", "norm", *state))
        case ["encoder", "encoder", "layer", block, "attention", leaf, *state] if leaf in _ATTENTION:
            return ".".join(("encoder", "layers", block, "self_attn", _ATTENTION[leaf], *state))
        case ["encoder", "encoder", "layer", block, "mlp", leaf, *state] if leaf in _MLP:
            return ".".join(("encoder", "layers", block, "mlp", _MLP[leaf], *state))
        case ["encoder", "encoder", "layer", block, "pre_attention_layer_norm", *state]:
            return ".".join(("encoder", "layers", block, "input_layernorm", *state))
        case ["encoder", "encoder", "layer", block, "pre_mlp_layer_norm", *state]:
            return ".".join(("encoder", "layers", block, "pre_mlp_layernorm", *state))
        case ["decoder", "embed_tokens", *state]:
            return ".".join(("decoder", "token_embedding", *state))
        case ["decoder", "final_layer_norm", *state]:
            return ".".join(("decoder", "norm", *state))
        case ["decoder", "lm_head", *state]:
            return ".".join(("lm_head", *state))
        case ["decoder", "layer", block, section, "layer_norm", *state] if section in _DECODER_NORMS:
            return ".".join(("decoder", "layers", block, _DECODER_NORMS[section], *state))
        case ["decoder", "layer", block, "self_attention", "attention", leaf, *state]:
            return ".".join(("decoder", "layers", block, "self_attn", _ATTENTION.get(leaf, leaf), *state))
        case ["decoder", "layer", block, "encoder_decoder_attention", "attention", leaf, *state]:
            return ".".join(("decoder", "layers", block, "cross_attn", _ATTENTION.get(leaf, leaf), *state))
        case ["decoder", "layer", block, "mlp", "DenseReluDense", leaf, *state] if leaf in _MLP:
            return ".".join(("decoder", "layers", block, "mlp", _MLP[leaf], *state))
        case _:
            return name
