# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.maskformer.checkpoint import checkpoint_key
from .swin import SwinQModel


class MaskFormerQModel(SwinQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.maskformer.configuration.MaskFormerConfig",
        model_class="gptqmodel.models.ports.maskformer.modeling.MaskFormerForInstanceSegmentation",
        processor_class="gptqmodel.models.ports.maskformer.processing.MaskFormerProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.SEMANTIC_SEGMENTATION]
    calibration_device_modules = (*SwinQModel.calibration_device_modules, "hidden_states_norms")
    lm_head = "class_predictor"


class MaskFormerFeaturesQModel(MaskFormerQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(MaskFormerQModel.loader, model_class="gptqmodel.models.ports.maskformer.modeling.MaskFormerModel")
    modality = []
    lm_head = "final_layernorm"
