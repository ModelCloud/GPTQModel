# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..local import LocalModelLoader
from ..ports.cvt.checkpoint import checkpoint_key
from .vit import ViTQModel


class CvtQModel(ViTQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.cvt.configuration.CvtConfig",
        model_class="gptqmodel.models.ports.cvt.modeling.CvtForImageClassification",
        processor_class="gptqmodel.models.ports.convnext.processing.ConvNextProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("stages.0", "stages.1", "stages.2.embedder")
    module_tree = ["stages", "2", *ViTQModel.module_tree[2:]]
