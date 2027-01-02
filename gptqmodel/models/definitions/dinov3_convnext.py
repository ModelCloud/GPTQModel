# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.dinov3_convnext.checkpoint import checkpoint_key
from .convnext import ConvNextQModel


class DINOv3ConvNextQModel(ConvNextQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.dinov3_convnext.configuration.DINOv3ConvNextConfig",
        model_class="gptqmodel.models.ports.dinov3_convnext.modeling.DINOv3ConvNextModel",
        processor_class="gptqmodel.models.ports.dinov3_vit.processing.DINOv3ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = []
    lm_head = "layernorm"


class DINOv3ConvNextBackboneQModel(DINOv3ConvNextQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(
        DINOv3ConvNextQModel.loader,
        model_class="gptqmodel.models.ports.dinov3_convnext.modeling.DINOv3ConvNextBackbone",
    )
    lm_head = None
