# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.rf_detr.checkpoint import checkpoint_key
from .depth_anything import DepthAnythingQModel


class RfDetrQModel(DepthAnythingQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.rf_detr.configuration.RfDetrConfig",
        model_class="gptqmodel.models.ports.rf_detr.modeling.RfDetrForObjectDetection",
        processor_class="gptqmodel.models.ports.rf_detr.processing.RfDetrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = []
    lm_head = "class_embed"


class RfDetrSegmentationQModel(RfDetrQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        RfDetrQModel.loader,
        model_class="gptqmodel.models.ports.rf_detr.segmentation.RfDetrForInstanceSegmentation",
    )


class RfDetrFeaturesQModel(RfDetrQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(RfDetrQModel.loader, model_class="gptqmodel.models.ports.rf_detr.modeling.RfDetrModel")
    lm_head = "decoder.final_layernorm"


def rf_detr_definition(architectures):
    if architectures and list(architectures) == ["RfDetrModel"]:
        return RfDetrFeaturesQModel
    if architectures and list(architectures) == ["RfDetrForInstanceSegmentation"]:
        return RfDetrSegmentationQModel
    if architectures and list(architectures) != ["RfDetrForObjectDetection"]:
        raise ValueError("Unsupported RF-DETR architecture")
    return RfDetrQModel
