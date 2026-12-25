# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned dots.ocr port: configuration, modeling and processing."""

from .configuration import DotsOCRConfig, DotsVisionConfig
from .modeling import (
    DotsOCRForCausalLM,
    DotsOCRTextModel,
    DotsVisionAttention,
    DotsVisionBlock,
    DotsVisionMerger,
    DotsVisionMLP,
    DotsVisionPatchEmbedding,
    DotsVisionTower,
)
from .tokenization import DotsOCRTokenizer


def __getattr__(name: str):
    if name in {"DEFAULT_CHAT_TEMPLATE", "DotsImageProcessor", "DotsVLProcessor"}:
        from . import processing

        return getattr(processing, name)
    raise AttributeError(name)


__all__ = [
    "DEFAULT_CHAT_TEMPLATE",
    "DotsImageProcessor",
    "DotsOCRConfig",
    "DotsOCRForCausalLM",
    "DotsOCRTextModel",
    "DotsOCRTokenizer",
    "DotsVLProcessor",
    "DotsVisionAttention",
    "DotsVisionBlock",
    "DotsVisionConfig",
    "DotsVisionMLP",
    "DotsVisionMerger",
    "DotsVisionPatchEmbedding",
    "DotsVisionTower",
]
