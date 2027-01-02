# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from .configuration import Florence2Config, Florence2VisionConfig
from .modeling import Florence2ForConditionalGeneration, Florence2Model


def __getattr__(name: str):
    if name == "Florence2Processor":
        from .processing import Florence2Processor

        return Florence2Processor
    raise AttributeError(name)


__all__ = ["Florence2Config", "Florence2ForConditionalGeneration", "Florence2Model", "Florence2Processor", "Florence2VisionConfig"]
