# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.dinov3_vit.checkpoint import checkpoint_key
from .dinov2 import Dinov2QModel


class DINOv3ViTQModel(Dinov2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.dinov3_vit.configuration.DINOv3ViTConfig",
        model_class="gptqmodel.models.ports.dinov3_vit.modeling.DINOv3ViTModel",
        processor_class="gptqmodel.models.ports.dinov3_vit.processing.DINOv3ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)


class DINOv3ViTBackboneQModel(DINOv3ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        DINOv3ViTQModel.loader,
        model_class="gptqmodel.models.ports.dinov3_vit.modeling.DINOv3ViTBackbone",
    )
