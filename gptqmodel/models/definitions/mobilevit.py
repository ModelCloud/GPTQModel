# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..local import LocalModelLoader
from ..ports.mobilevit.checkpoint import checkpoint_key
from .vit import ViTQModel


class MobileViTQModel(ViTQModel):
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
