# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize YOLOS encoder projections."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.vit.checkpoint import checkpoint_key
from ..ports.yolos.checkpoint import feature_key
from .vit import ViTQModel
from .vit_msn import ViTMSNQModel


class YolosQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.yolos.configuration.YolosConfig",
        model_class="gptqmodel.models.ports.yolos.modeling.YolosForObjectDetection",
        processor_class="gptqmodel.models.ports.yolos.processing.YolosProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    modality = []
    lm_head = "class_labels_classifier"


class YolosFeaturesQModel(ViTMSNQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=YolosQModel.loader.config_class,
        model_class="gptqmodel.models.ports.yolos.modeling.YolosModel",
        processor_class=YolosQModel.loader.processor_class,
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = staticmethod(feature_key)
