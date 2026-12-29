# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Data2VecVision classifier encoder blocks."""

from ..local import LocalModelLoader
from ..ports.data2vec_vision.checkpoint import checkpoint_key
from .vit import ViTQModel


class Data2VecVisionQModel(ViTQModel):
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
