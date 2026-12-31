# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.vit_hybrid.checkpoint import checkpoint_key, feature_key
from .vit import ViTQModel
from .vit_msn import ViTMSNQModel


class ViTHybridQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.vit_hybrid.configuration.ViTHybridConfig",
        model_class="gptqmodel.models.ports.vit_hybrid.modeling.ViTHybridForImageClassification",
        processor_class="gptqmodel.models.ports.vit_hybrid.processing.ViTHybridProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)


class ViTHybridFeaturesQModel(ViTMSNQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=ViTHybridQModel.loader.config_class,
        model_class="gptqmodel.models.ports.vit_hybrid.modeling.ViTHybridModel",
        processor_class=ViTHybridQModel.loader.processor_class,
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = staticmethod(feature_key)
