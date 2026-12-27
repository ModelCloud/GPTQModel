# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve released image and video CLIP tensor paths at checkpoint ingress."""


def checkpoint_key(name):
    from ..llava_next.modeling import checkpoint_key as llava_checkpoint_key

    key = name.removeprefix("model.")
    for external, native in (("image_tower", "vision_tower"), ("video_tower", "video_tower")):
        prefix = f"{external}."
        if key.startswith(prefix):
            path = key.removeprefix(prefix).removeprefix("vision_model.")
            name = f"model.{native}.{path}"
            break
    return llava_checkpoint_key(name)
