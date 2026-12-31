# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize BEiT encoder blocks."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.beit.checkpoint import checkpoint_key
from .vit import ViTQModel


class BeitQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.beit.configuration.BeitConfig",
        model_class="gptqmodel.models.ports.beit.modeling.BeitForImageClassification",
        processor_class="gptqmodel.models.ports.vit.processing.ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("beit.embedder",)
    module_tree = ["beit", *ViTQModel.module_tree[1:]]


class BeitFeaturesQModel(BeitQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    # The direct key mapper covers both bare and classifier-prefixed checkpoints.
    CHECKPOINT_MAP = ()
    loader = LocalModelLoader(
        config_class=BeitQModel.loader.config_class,
        model_class="gptqmodel.models.ports.beit.modeling.BeitModel",
        processor_class=BeitQModel.loader.processor_class,
        checkpoint_key_for_load=checkpoint_key,
    )
    modality = []
    lm_head = "beit.final_layernorm"


class BeitSegmentationQModel(BeitQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=BeitQModel.loader.config_class,
        model_class="gptqmodel.models.ports.beit.segmentation.BeitForSemanticSegmentation",
        processor_class="gptqmodel.models.ports.segformer.processing.SegformerProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    modality = [MODALITY.SEMANTIC_SEGMENTATION]
    lm_head = "decode_head.classifier"


class BeitMaskedQModel(BeitQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=BeitQModel.loader.config_class,
        model_class="gptqmodel.models.ports.beit.masked.BeitForMaskedImageModeling",
        processor_class=BeitQModel.loader.processor_class,
        checkpoint_key_for_load=checkpoint_key,
    )
    modality = []
    calibration_device_modules = ("beit.embedder", "beit.position_bias")
    lm_head = "lm_head"


def beit_definition(architectures):
    if architectures == ["BeitModel"]:
        return BeitFeaturesQModel
    if architectures == ["BeitForMaskedImageModeling"]:
        return BeitMaskedQModel
    if architectures == ["BeitForSemanticSegmentation"]:
        return BeitSegmentationQModel
    return BeitQModel
