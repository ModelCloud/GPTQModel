# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Beit classifier encoder blocks."""

from ..local import LocalModelLoader
from ..ports.beit.checkpoint import checkpoint_key
from .vit import ViTQModel


class BeitQModel(ViTQModel):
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
