# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.dinov2.checkpoint import checkpoint_key
from .depth_anything import DepthAnythingQModel


class Dinov2QModel(DepthAnythingQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.dinov2.configuration.Dinov2Config",
        model_class="gptqmodel.models.ports.dinov2.modeling.Dinov2Model",
        processor_class="gptqmodel.models.ports.dinov2.processing.Dinov2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = []
    calibration_device_modules = ("embedder",)
    lm_head = "final_layernorm"
    module_tree = DepthAnythingQModel.module_tree[1:]


class Dinov2WithRegistersQModel(Dinov2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.dinov2.configuration.Dinov2WithRegistersConfig",
        model_class="gptqmodel.models.ports.dinov2.modeling.Dinov2WithRegistersModel",
        processor_class=Dinov2QModel.loader.processor_class,
        checkpoint_key_for_load=checkpoint_key,
    )


class Dinov2ClassificationQModel(Dinov2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        Dinov2QModel.loader,
        model_class="gptqmodel.models.ports.dinov2.modeling.Dinov2ForImageClassification",
    )
    modality = [MODALITY.IMAGE_CLASSIFICATION]
    lm_head = "classifier"


class Dinov2WithRegistersClassificationQModel(Dinov2ClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        Dinov2WithRegistersQModel.loader,
        model_class="gptqmodel.models.ports.dinov2.modeling.Dinov2WithRegistersForImageClassification",
    )


class Dinov2BackboneQModel(Dinov2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        Dinov2QModel.loader,
        model_class="gptqmodel.models.ports.dinov2.modeling.Dinov2Backbone",
    )


class Dinov2WithRegistersBackboneQModel(Dinov2WithRegistersQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        Dinov2WithRegistersQModel.loader,
        model_class="gptqmodel.models.ports.dinov2.modeling.Dinov2WithRegistersBackbone",
    )


def dinov2_definition(model_type, architectures):
    if model_type == "dinov2_with_registers":
        if architectures and list(architectures) == ["Dinov2WithRegistersBackbone"]:
            return Dinov2WithRegistersBackboneQModel
        if architectures and list(architectures) == ["Dinov2WithRegistersForImageClassification"]:
            return Dinov2WithRegistersClassificationQModel
        return Dinov2WithRegistersQModel
    if architectures and list(architectures) == ["Dinov2Backbone"]:
        return Dinov2BackboneQModel
    if architectures and list(architectures) == ["Dinov2ForImageClassification"]:
        return Dinov2ClassificationQModel
    return Dinov2QModel
