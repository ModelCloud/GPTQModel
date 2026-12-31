# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.mobilevit.checkpoint import checkpoint_key
from .vit import ViTQModel


class MobileViTQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mobilevit.configuration.MobileViTConfig",
        model_class="gptqmodel.models.ports.mobilevit.modeling.MobileViTForImageClassification",
        processor_class="gptqmodel.models.ports.mobilevit.processing.MobileViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = (
        "conv_stem", "stages.0", "stages.1", "stages.2", "stages.3",
        "stages.4.downsampling_layer", "stages.4.conv_kxk", "stages.4.conv_1x1",
    )
    module_tree = ["stages", "4", *ViTQModel.module_tree[1:]]


class MobileViTFeaturesQModel(MobileViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        MobileViTQModel.loader,
        model_class="gptqmodel.models.ports.mobilevit.modeling.MobileViTModel",
    )
    modality = []
    lm_head = "conv_1x1_exp"


class MobileViTSegmentationQModel(MobileViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        MobileViTQModel.loader,
        model_class="gptqmodel.models.ports.mobilevit.modeling.MobileViTForSemanticSegmentation",
    )
    modality = [MODALITY.SEMANTIC_SEGMENTATION]
    lm_head = "segmentation_head"


def mobilevit_definition(architectures):
    if architectures and list(architectures) == ["MobileViTModel"]:
        return MobileViTFeaturesQModel
    if architectures and list(architectures) == ["MobileViTForSemanticSegmentation"]:
        return MobileViTSegmentationQModel
    if architectures and list(architectures) != ["MobileViTForImageClassification"]:
        raise ValueError("Unsupported MobileViT architecture")
    return MobileViTQModel
