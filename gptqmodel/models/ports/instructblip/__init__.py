# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from .configuration import InstructBlipConfig, InstructBlipVideoConfig
from .modeling import (
    InstructBlipForConditionalGeneration,
    InstructBlipModel,
    InstructBlipVideoForConditionalGeneration,
)


def __getattr__(name: str):
    if name in {"InstructBlipProcessor", "InstructBlipVideoProcessor"}:
        from . import processing

        return getattr(processing, name)
    raise AttributeError(name)


__all__ = [
    "InstructBlipConfig",
    "InstructBlipForConditionalGeneration",
    "InstructBlipModel",
    "InstructBlipProcessor",
    "InstructBlipVideoConfig",
    "InstructBlipVideoForConditionalGeneration",
    "InstructBlipVideoProcessor",
]
