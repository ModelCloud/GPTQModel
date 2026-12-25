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
from .processing import (
    DEFAULT_CHAT_TEMPLATE,
    DotsImageProcessor,
    DotsOCRTokenizer,
    DotsVLProcessor,
)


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
