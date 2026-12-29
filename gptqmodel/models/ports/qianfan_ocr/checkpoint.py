# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

_VISION_LEAVES = {
    "class_embedding": "cls_token",
    "position_embedding": "position_embeddings",
    "patch_embedding": "patch_embeddings.projection",
    "attn": "self_attn",
    "qkv": "fused_qkv",
    "proj": "out",
    "norm1": "layernorm_before",
    "norm2": "layernorm_after",
    "fc1": "up",
    "fc2": "down",
    "ls1": "lambda_1",
    "ls2": "lambda_2",
}

_TEXT_LEAVES = {
    "embed_tokens": "token_embedding",
    "q_proj": "q",
    "k_proj": "k",
    "v_proj": "v",
    "o_proj": "out",
    "gate_proj": "gate",
    "up_proj": "up",
    "down_proj": "down",
}

_PROJECTOR = {"0": "layer_norm", "1": "linear_1", "3": "linear_2"}


def vision_checkpoint_key(name):
    name = name.replace("encoder.layers.", "encoder.layer.")
    return ".".join(_VISION_LEAVES.get(part, part) for part in name.split("."))


def checkpoint_key(name):
    if name.startswith("vision_model."):
        return "model.vision_tower." + vision_checkpoint_key(name.removeprefix("vision_model."))
    if name.startswith("language_model.model."):
        parts = name.removeprefix("language_model.model.").split(".")
        return "model.language_model." + ".".join(_TEXT_LEAVES.get(part, part) for part in parts)
    if name.startswith("language_model.lm_head."):
        return name.removeprefix("language_model.")
    if name.startswith("mlp1."):
        _, index, suffix = name.split(".", 2)
        if index in _PROJECTOR:
            return f"model.multi_modal_projector.{_PROJECTOR[index]}.{suffix}"
    return name
