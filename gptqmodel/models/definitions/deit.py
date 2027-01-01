# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize DeiT encoder blocks for classification, features and patch reconstruction."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.deit.checkpoint import checkpoint_key, feature_key
from .vit import ViTQModel
from .vit_msn import ViTMSNQModel


class DeiTQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.deit.configuration.DeiTConfig",
        model_class="gptqmodel.models.ports.deit.modeling.DeiTForImageClassificationWithTeacher",
        processor_class="gptqmodel.models.ports.deit.processing.DeiTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("deit.embedder",)
    lm_head = "cls_classifier"
    module_tree = ["deit", *ViTQModel.module_tree[1:]]


class DeiTSingleHeadQModel(DeiTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(DeiTQModel.loader, model_class="gptqmodel.models.ports.deit.modeling.DeiTForImageClassification")
    lm_head = "classifier"


class DeiTMaskedQModel(DeiTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(DeiTQModel.loader, model_class="gptqmodel.models.ports.deit.modeling.DeiTForMaskedImageModeling")
    modality = [MODALITY.MASKED_IMAGE_MODELING]
    lm_head = "decoder.0"


class DeiTFeaturesQModel(ViTMSNQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=DeiTQModel.loader.config_class,
        model_class="gptqmodel.models.ports.deit.modeling.DeiTModel",
        processor_class=DeiTQModel.loader.processor_class,
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = staticmethod(feature_key)
