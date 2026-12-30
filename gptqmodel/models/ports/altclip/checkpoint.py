# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..chinese_clip.checkpoint import checkpoint_key as clip_key


def checkpoint_key(name):
    return clip_key(name.replace("roberta.encoder.layer.", "roberta.encoder.layers."))
