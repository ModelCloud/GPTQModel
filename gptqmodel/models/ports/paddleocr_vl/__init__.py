# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from .configuration_paddleocr_vl import PaddleOCRVisionConfig, PaddleOCRVLConfig
from .modeling_paddleocr_vl import PaddleOCRVLForConditionalGeneration


def __getattr__(name: str):
    if name == "PaddleOCRVLImageProcessor":
        from .image_processing_paddleocr_vl import PaddleOCRVLImageProcessor

        return PaddleOCRVLImageProcessor
    if name == "PaddleOCRVLProcessor":
        from .processing_paddleocr_vl import PaddleOCRVLProcessor

        return PaddleOCRVLProcessor
    raise AttributeError(name)


__all__ = [
    "PaddleOCRVLConfig",
    "PaddleOCRVisionConfig",
    "PaddleOCRVLForConditionalGeneration",
    "PaddleOCRVLImageProcessor",
    "PaddleOCRVLProcessor",
]
