# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.mask2former.checkpoint import checkpoint_key
from .swin import SwinQModel


class Mask2FormerQModel(SwinQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mask2former.configuration.Mask2FormerConfig",
        model_class="gptqmodel.models.ports.mask2former.modeling.Mask2FormerForUniversalSegmentation",
        processor_class="gptqmodel.models.ports.maskformer.processing.MaskFormerProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.SEMANTIC_SEGMENTATION]
    calibration_device_modules = (*SwinQModel.calibration_device_modules, "hidden_states_norms")
    lm_head = "class_predictor"


class Mask2FormerFeaturesQModel(Mask2FormerQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA
    loader = replace(Mask2FormerQModel.loader, model_class="gptqmodel.models.ports.mask2former.modeling.Mask2FormerModel")
    modality = []
    lm_head = "decoder.layernorm"
