# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the T5 decoder in native UDOP document understanding checkpoints."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import DecoderCheckpointLoader
from ..ports.udop.checkpoint import (
    FEATURE_LAZY_ALIASES,
    LAZY_CHECKPOINT_ALIASES,
    checkpoint_key,
    checkpoint_key_for_lazy_load,
    feature_checkpoint_key,
    feature_lazy_key,
)
from .t5 import T5QModel


class UdopQModel(T5QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.udop.configuration.UdopConfig",
        model_class="gptqmodel.models.ports.udop.modeling.UdopForConditionalGeneration",
        processor_class="gptqmodel.models.ports.udop.processing.UdopProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key_for_lazy_load)
    lazy_checkpoint_aliases = LAZY_CHECKPOINT_ALIASES
    require_load_processor = True
    modality = [MODALITY.IMAGE_TO_TEXT]
    calibration_device_modules = ("encoder",)


class UdopFeaturesQModel(UdopQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        UdopQModel.loader,
        model_class="gptqmodel.models.ports.udop.modeling.UdopModel",
        checkpoint_key_for_load=feature_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(feature_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(feature_lazy_key)
    lazy_checkpoint_aliases = FEATURE_LAZY_ALIASES
    modality = []
    lm_head = "decoder.norm"


def udop_definition(architectures):
    if architectures == ["UdopModel"]:
        return UdopFeaturesQModel
    return UdopQModel
