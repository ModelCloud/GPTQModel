# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned Kimi-VL A3B-Instruct port."""

from .configuration_kimi_vl import (
    KimiVLConfig,
    KimiVLTextConfig,
    KimiVLVisionConfig,
)
from .modeling_kimi_vl import KimiVLForConditionalGeneration
from .tokenization_kimi_vl import KimiVLTokenizer


def __getattr__(name: str):
    # The processors need Pillow (the optional `media` extra); the config,
    # model and tokenizer do not.
    if name == "KimiVLImageProcessor":
        from .image_processing_kimi_vl import KimiVLImageProcessor

        return KimiVLImageProcessor
    if name == "KimiVLProcessor":
        from .processing_kimi_vl import KimiVLProcessor

        return KimiVLProcessor
    raise AttributeError(name)


__all__ = [
    "KimiVLConfig",
    "KimiVLForConditionalGeneration",
    "KimiVLImageProcessor",
    "KimiVLProcessor",
    "KimiVLTextConfig",
    "KimiVLTokenizer",
    "KimiVLVisionConfig",
]
