# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.lw_detr.checkpoint import checkpoint_key
from .depth_anything import DepthAnythingQModel


class LwDetrQModel(DepthAnythingQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.lw_detr.configuration.LwDetrConfig",
        model_class="gptqmodel.models.ports.lw_detr.modeling.LwDetrForObjectDetection",
        processor_class="gptqmodel.models.ports.conditional_detr.processing.ConditionalDetrProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = []
    calibration_device_modules = ("model.backbone.embedder",)
    lm_head = "class_labels_classifier"
    module_tree = ["model", "backbone", *DepthAnythingQModel.module_tree[2:]]
