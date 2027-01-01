# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.detr.checkpoint import checkpoint_key, feature_key
from .d_fine import DFineQModel


class DetrQModel(DFineQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.detr.configuration.DetrConfig",
        model_class="gptqmodel.models.ports.detr.modeling.DetrForObjectDetection",
        processor_class="gptqmodel.models.ports.detr.processing.DetrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("model.backbone", "model.input_projection")
    lm_head = "class_labels_classifier"


class DetrSegmentationQModel(DetrQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        DetrQModel.loader,
        model_class="gptqmodel.models.ports.detr.segmentation.DetrForSegmentation",
    )


class DetrFeaturesQModel(DetrQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        DetrQModel.loader,
        model_class="gptqmodel.models.ports.detr.features.DetrModel",
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = staticmethod(feature_key)
    lm_head = "model.decoder.layernorm"


def detr_definition(architectures):
    if architectures and list(architectures) == ["DetrModel"]:
        return DetrFeaturesQModel
    if architectures and list(architectures) == ["DetrForSegmentation"]:
        return DetrSegmentationQModel
    if architectures and list(architectures) != ["DetrForObjectDetection"]:
        raise ValueError("Unsupported DETR architecture")
    return DetrQModel


class TableTransformerQModel(DetrQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.detr.configuration.TableTransformerConfig",
        model_class="gptqmodel.models.ports.detr.modeling.TableTransformerForObjectDetection",
        processor_class="gptqmodel.models.ports.detr.processing.DetrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
