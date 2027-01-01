# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.dpt.checkpoint import checkpoint_key, feature_key, segmentation_key
from .vit import ViTQModel
from .vit_msn import ViTMSNQModel


class DPTQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.dpt.configuration.DPTConfig",
        model_class="gptqmodel.models.ports.dpt.modeling.DPTForDepthEstimation",
        processor_class="gptqmodel.models.ports.dpt.processing.DPTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.IMAGE_TO_DEPTH]
    lm_head = "depth_head"


class DPTSegmentationQModel(DPTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=DPTQModel.loader.config_class,
        model_class="gptqmodel.models.ports.dpt.modeling.DPTForSemanticSegmentation",
        processor_class=DPTQModel.loader.processor_class,
        checkpoint_key_for_load=segmentation_key,
    )
    checkpoint_key_for_load = staticmethod(segmentation_key)
    checkpoint_key_for_lazy_load = staticmethod(segmentation_key)
    modality = [MODALITY.SEMANTIC_SEGMENTATION]
    lm_head = "decode_head.classifier"


def dpt_definition(architectures):
    if architectures == ["DPTModel"]:
        return DPTFeaturesQModel
    if architectures == ["DPTForSemanticSegmentation"]:
        return DPTSegmentationQModel
    return DPTQModel


class DPTFeaturesQModel(ViTMSNQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=DPTQModel.loader.config_class,
        model_class="gptqmodel.models.ports.dpt.modeling.DPTModel",
        processor_class=DPTQModel.loader.processor_class,
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = staticmethod(feature_key)
