# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 4 port."""

from .configuration_mistral_large4 import (
    MistralLarge4Config,
    MistralLarge4TextConfig,
    MistralLarge4VisionConfig,
)
from .modeling_mistral_large4 import (
    MistralLarge4Cache,
    MistralLarge4CacheLayer,
    MistralLarge4ForCausalLM,
    MistralLarge4ForConditionalGeneration,
    MistralLarge4ImageFeatures,
    MistralLarge4Model,
    MistralLarge4TextModel,
    MistralLarge4VisionModel,
)


def __getattr__(name):
    if name in ("MistralLarge4ImageProcessor", "MistralLarge4Processor"):
        from . import processing_mistral_large4

        return getattr(processing_mistral_large4, name)
    raise AttributeError(name)


__all__ = [
    "MistralLarge4Config",
    "MistralLarge4TextConfig",
    "MistralLarge4VisionConfig",
    "MistralLarge4Model",
    "MistralLarge4TextModel",
    "MistralLarge4VisionModel",
    "MistralLarge4ForConditionalGeneration",
    "MistralLarge4ForCausalLM",
    "MistralLarge4Cache",
    "MistralLarge4CacheLayer",
    "MistralLarge4ImageFeatures",
    "MistralLarge4Processor",
    "MistralLarge4ImageProcessor",
]
