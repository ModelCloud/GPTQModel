# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate Kosmos-2.5 sharded checkpoint owners into the native layout."""

from ..kosmos2.checkpoint import checkpoint_key as kosmos_key
from ..pix2struct.checkpoint import checkpoint_key as pix2struct_key


def checkpoint_key(name):
    if name.startswith("vision_model."):
        vision = "encoder." + name.removeprefix("vision_model.")
        return "vision_model." + pix2struct_key(vision).removeprefix("encoder.")
    return kosmos_key(name).replace("text_model.segment_emb.", "text_model.segment_embedding.")
