# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Data2Vec Vision encoder blocks."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.data2vec_vision.checkpoint import checkpoint_key
from .vit import ViTQModel


class Data2VecVisionQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.data2vec_vision.configuration.Data2VecVisionConfig",
        model_class="gptqmodel.models.ports.data2vec_vision.modeling.Data2VecVisionForImageClassification",
        processor_class="gptqmodel.models.ports.vit.processing.ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("data2vec_vision.embedder",)
    module_tree = ["data2vec_vision", *ViTQModel.module_tree[1:]]


class Data2VecVisionFeaturesQModel(Data2VecVisionQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=Data2VecVisionQModel.loader.config_class,
        model_class="gptqmodel.models.ports.data2vec_vision.modeling.Data2VecVisionModel",
        processor_class=Data2VecVisionQModel.loader.processor_class,
        checkpoint_key_for_load=checkpoint_key,
    )
    modality = []
    calibration_device_modules = ("embedder", "position_bias")
    lm_head = "final_layernorm"
    module_tree = ViTQModel.module_tree[1:]


def data2vec_vision_definition(architectures):
    if architectures == ["Data2VecVisionModel"]:
        return Data2VecVisionFeaturesQModel
    return Data2VecVisionQModel
