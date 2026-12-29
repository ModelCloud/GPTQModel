# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..local import LocalModelLoader
from ..ports.convnext.checkpoint import checkpoint_key
from .vit import ViTQModel


class ConvNextQModel(ViTQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.convnext.configuration.ConvNextConfig",
        model_class="gptqmodel.models.ports.convnext.modeling.ConvNextForImageClassification",
        processor_class="gptqmodel.models.ports.convnext.processing.ConvNextProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("embeddings",)
    module_tree = ["encoder", "layers", "#", {
        "layernorm:!": (),
        "mlp": ("up:0", "down:1"),
    }]


class ConvNextV2QModel(ConvNextQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.convnext.configuration.ConvNextV2Config",
        model_class="gptqmodel.models.ports.convnext.modeling.ConvNextV2ForImageClassification",
        processor_class="gptqmodel.models.ports.convnext.processing.ConvNextProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
