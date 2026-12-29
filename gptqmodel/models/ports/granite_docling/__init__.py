# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from .configuration import GraniteDoclingConfig, GraniteDoclingTextConfig, GraniteDoclingVisionConfig
from .modeling import (
    GraniteDoclingForConditionalGeneration,
    GraniteDoclingModel,
    GraniteDoclingTextModel,
    GraniteDoclingVisionModel,
)


def __getattr__(name: str):
    # The processors need torchvision (the optional `media` extra); the config
    # and model do not.
    if name in ("GraniteDoclingImageProcessor", "GraniteDoclingProcessor"):
        from . import processing

        return getattr(processing, name)
    raise AttributeError(name)


__all__ = [
    "GraniteDoclingProcessor",
    "GraniteDoclingImageProcessor",
    "GraniteDoclingModel",
    "GraniteDoclingConfig",
    "GraniteDoclingTextConfig",
    "GraniteDoclingVisionConfig",
    "GraniteDoclingForConditionalGeneration",
    "GraniteDoclingTextModel",
    "GraniteDoclingVisionModel",
]
