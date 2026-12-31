# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize YOLOS encoder projections."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.vit.checkpoint import checkpoint_key
from .vit import ViTQModel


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
