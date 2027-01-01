# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.conditional_detr.checkpoint import checkpoint_key, feature_key
from .d_fine import DFineQModel


class ConditionalDetrQModel(DFineQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.conditional_detr.configuration.ConditionalDetrConfig",
        model_class="gptqmodel.models.ports.conditional_detr.modeling.ConditionalDetrForObjectDetection",
        processor_class="gptqmodel.models.ports.conditional_detr.processing.ConditionalDetrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("model.backbone", "model.input_projection")
    lm_head = "class_labels_classifier"


class ConditionalDetrFeaturesQModel(ConditionalDetrQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        ConditionalDetrQModel.loader,
        model_class="gptqmodel.models.ports.conditional_detr.features.ConditionalDetrModel",
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = staticmethod(feature_key)
    lm_head = "model.decoder.layernorm"
