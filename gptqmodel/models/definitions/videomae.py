# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize VideoMAE classifier encoder blocks."""

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.videomae.checkpoint import checkpoint_key
from .vit import ViTQModel


class VideoMAEQModel(ViTQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.videomae.configuration.VideoMAEConfig",
        model_class="gptqmodel.models.ports.videomae.modeling.VideoMAEForVideoClassification",
        processor_class="gptqmodel.models.ports.videomae.processing.VideoMAEProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.VIDEO_CLASSIFICATION]
    calibration_device_modules = ("videomae.embedder",)
    module_tree = ["videomae", *ViTQModel.module_tree[1:]]
