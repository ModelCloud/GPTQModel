# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Map Apertus vision-tokenizer checkpoint names to runtime tensor owners."""

import pcre


_VISION_PREFIX = "model.vision_tokenizer.encoder."
_RELEASE_STAGES = pcre.compile(r"down\.(\d+)\.(?:(block|attn)\.(\d+)\.|(downsample)\.)")


def vision_checkpoint_key(name: str) -> str:
    if not name.startswith(_VISION_PREFIX):
        return name
    field = name.removeprefix(_VISION_PREFIX)
    if field.startswith("mid.attn_1."):
        return f"{_VISION_PREFIX}mid.self_attn.{field.removeprefix('mid.attn_1.')}"
    match = _RELEASE_STAGES.match(field)
    if match is None:
        return name
    stage, kind, block, downsample = match.groups()
    owner = downsample or f"layers.{block}.{'resnet' if kind == 'block' else 'self_attn'}"
    return f"{_VISION_PREFIX}stages.{stage}.{owner}.{field[match.end():]}"
