# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate released BLIP parameters to the native captioning and retrieval models."""

_VISION = {
    "layer_norm1": "input_layernorm",
    "layer_norm2": "post_attn_layernorm",
    "post_layernorm": "final_layernorm",
    "qkv": "fused_qkv",
    "projection": "out",
    "fc1": "up",
    "fc2": "down",
}
_TEXT = {
    "attention": "self_attn",
    "crossattention": "cross_attn",
    "word_embeddings": "token_embedding",
    "position_embeddings": "position_embedding",
    "query": "q",
    "key": "k",
    "value": "v",
}


def vision_checkpoint_key(name):
    return ".".join(_VISION.get(part, part) for part in name.removeprefix("vision_model.").split("."))


def checkpoint_key(name):
    if name.startswith("text_model."):
        return "text_model." + text_checkpoint_key(name.removeprefix("text_model."))
    if name.startswith("vision_model."):
        return "vision_model." + vision_checkpoint_key(name)
    if name.startswith(("text_decoder.bert.", "text_encoder.encoder.layer.", "text_encoder.embeddings.")):
        name = name.replace("text_encoder.encoder.layer.", "text_encoder.layers.")
        name = name.replace("text_decoder.bert.encoder.layer.", "text_decoder.layers.")
        name = name.replace("text_decoder.bert.embeddings.", "text_decoder.embeddings.")
        name = name.replace(".intermediate.dense.", ".mlp.up.")
        if ".attention." in name or ".crossattention." in name:
            name = name.replace(".output.dense.", ".output.out.")
        else:
            name = name.replace(".output.dense.", ".mlp.down.")
            name = name.replace(".output.LayerNorm.", ".final_layernorm.")
        return ".".join(_TEXT.get(part, part) for part in name.split("."))
    prefix = "text_decoder.cls.predictions."
    if name.startswith(prefix):
        suffix = name.removeprefix(prefix)
        # The legacy ZIP repeats predictions.bias at this tied alias.
        if suffix == "decoder.bias":
            return name
        if suffix.startswith("transform."):
            return "text_decoder.prediction_transform." + suffix.removeprefix("transform.")
        return "text_decoder.lm_head." + suffix.removeprefix("decoder.")
    return name


def text_checkpoint_key(name):
    rooted = "text_encoder." + name.removeprefix("text_encoder.")
    return checkpoint_key(rooted).removeprefix("text_encoder.")
