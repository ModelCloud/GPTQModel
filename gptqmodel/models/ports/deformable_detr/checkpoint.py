# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..detr.checkpoint import checkpoint_key as detection_key


def checkpoint_key(name):
    if name == "model.level_embed":
        return "model.level_embedding"
    return detection_key(
        name.replace("bbox_embed.0.", "bbox_predictor.")
        .replace("class_embed.0.", "class_labels_classifier.")
        .replace("model.input_proj.", "model.input_projection.")
        .replace(".attention_weights.", ".weight_projection.")
        .replace(".sampling_offsets.", ".offset_projection.")
        .replace(".value_proj.", ".v.")
        .replace(".output_proj.", ".out.")
    )


def feature_key(name):
    if name.removeprefix("model.") in ("level_embed", "level_embedding"):
        return "level_embedding.weight"
    return checkpoint_key("model." + name.removeprefix("model.")).removeprefix("model.")
