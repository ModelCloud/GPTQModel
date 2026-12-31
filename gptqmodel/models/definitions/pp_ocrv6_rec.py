# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize PP-OCRv6 SVTR blocks and the tiny temporal projection."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.pp_ocrv6_rec.checkpoint import checkpoint_key
from .pp_ocrv5_mobile_rec import PPOCRV5MobileRecQModel


_PORT = "gptqmodel.models.ports.pp_ocrv6_rec"


class PPOCRV6SmallRecQModel(PPOCRV5MobileRecQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=f"{_PORT}.configuration.PPOCRV6SmallRecConfig",
        model_class=f"{_PORT}.modeling.PPOCRV6SmallRecForTextRecognition",
        processor_class=f"{_PORT}.processing.PPOCRV6SmallRecProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)


class PPOCRV6TinyRecQModel(PPOCRV6SmallRecQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class=f"{_PORT}.configuration.PPOCRV6TinyRecConfig",
        model_class=f"{_PORT}.modeling.PPOCRV6TinyRecForTextRecognition",
        processor_class=f"{_PORT}.processing.PPOCRV6TinyRecProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    module_tree = ["encoder", "layers", "#", {"": ("projection:0",)}]
