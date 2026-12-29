# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..local import LocalModelLoader
from ..ports.focalnet.checkpoint import checkpoint_key
from .vit import ViTQModel


class FocalNetQModel(ViTQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.focalnet.configuration.FocalNetConfig",
        model_class="gptqmodel.models.ports.focalnet.modeling.FocalNetForImageClassification",
        processor_class="gptqmodel.models.ports.dinov2.processing.Dinov2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("embeddings",)
    module_tree = ["encoder", "layers", "#", {
        "norm1:!": (),
        # The joint input includes three scalar gates, so its output width is unaligned.
        "modulation": ("projection_in:!", "projection_out:0"),
        "norm2:!": (),
        "mlp": ("up:1", "down:2"),
    }]
