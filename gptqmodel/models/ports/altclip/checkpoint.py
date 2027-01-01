# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..chinese_clip.checkpoint import checkpoint_key as clip_key


def checkpoint_key(name):
    return clip_key(name.replace("roberta.encoder.layer.", "roberta.encoder.layers."))


def vision_checkpoint_key(name):
    if name.startswith(("embeddings.", "encoder.", "pre_layrnorm.", "post_layernorm.", "final_layernorm.")):
        name = "vision_model." + name
    return checkpoint_key(name)


def text_checkpoint_key(name):
    return checkpoint_key(name.removeprefix("text_model."))
