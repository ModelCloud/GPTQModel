# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.zoedepth.checkpoint import checkpoint_key
from .vit import ViTQModel


class ZoeDepthQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.zoedepth.configuration.ZoeDepthConfig",
        model_class="gptqmodel.models.ports.zoedepth.modeling.ZoeDepthForDepthEstimation",
        processor_class="gptqmodel.models.ports.zoedepth.processing.ZoeDepthProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.IMAGE_TO_DEPTH]
    lm_head = "metric_head"
    calibration_device_modules = ("backbone.embedder",)
    module_tree = ["backbone", *ViTQModel.module_tree[1:]]
