# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize ViT-MAE encoder blocks."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.vit_mae.checkpoint import checkpoint_key, encoder_checkpoint_key
from .vit import ViTQModel
from .vit_msn import ViTMSNQModel


class ViTMAEQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.vit_mae.configuration.ViTMAEConfig",
        model_class="gptqmodel.models.ports.vit_mae.modeling.ViTMAEForPreTraining",
        processor_class="gptqmodel.models.ports.vit.processing.ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.MASKED_IMAGE_MODELING]
    lm_head = "decoder.prediction"


class ViTMAEFeaturesQModel(ViTMSNQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=ViTMAEQModel.loader.config_class,
        model_class="gptqmodel.models.ports.vit_mae.modeling.ViTMAEModel",
        processor_class=ViTMAEQModel.loader.processor_class,
        checkpoint_key_for_load=encoder_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(encoder_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(encoder_checkpoint_key)
