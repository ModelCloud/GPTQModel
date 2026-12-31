# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize DeiT classifier encoder blocks."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.deit.checkpoint import checkpoint_key
from .vit import ViTQModel


class DeiTQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.deit.configuration.DeiTConfig",
        model_class="gptqmodel.models.ports.deit.modeling.DeiTForImageClassificationWithTeacher",
        processor_class="gptqmodel.models.ports.deit.processing.DeiTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("deit.embedder",)
    lm_head = "cls_classifier"
    module_tree = ["deit", *ViTQModel.module_tree[1:]]
