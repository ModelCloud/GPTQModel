# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.checkpoint import checkpoint_key as vit_key


def checkpoint_key(name):
    name = name.removeprefix("flava.")
    tower, _, field = name.partition(".")
    if tower == "text_model" and field.startswith("embeddings."):
        return name.replace(".word_embeddings.", ".token_embedding.")
    if name == "multimodal_model.cls_token":
        return "multimodal_model.class_embedding"
    if tower in ("text_model", "image_model", "multimodal_model"):
        return tower + "." + vit_key("vit." + field).removeprefix("vit.")
    return name


def image_key(name):
    name = name.removeprefix("flava.").removeprefix("image_model.")
    if name == "embeddings.mask_token":
        return "embedder.mask_embedding"
    return vit_key("vit." + name).removeprefix("vit.")


def text_checkpoint_key(name):
    field = name.removeprefix("flava.").removeprefix("text_model.")
    return checkpoint_key("text_model." + field).removeprefix("text_model.")


def multimodal_checkpoint_key(name):
    field = name.removeprefix("flava.").removeprefix("multimodal_model.")
    if field == "cls_token":
        return "embedder.class_embedding"
    return checkpoint_key("multimodal_model." + field).removeprefix("multimodal_model.")
