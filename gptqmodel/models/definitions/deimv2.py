# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pack DEIMv2 projections using the shared intra-scale encoder plan."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.deimv2.checkpoint import checkpoint_key, feature_key
from .d_fine import DFineQModel


class Deimv2QModel(DFineQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.deimv2.configuration.Deimv2Config",
        model_class="gptqmodel.models.ports.deimv2.modeling.Deimv2ForObjectDetection",
        processor_class="gptqmodel.models.ports.d_fine.processing.DFineProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)


class Deimv2FeaturesQModel(Deimv2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=Deimv2QModel.loader.config_class,
        model_class="gptqmodel.models.ports.deimv2.features.Deimv2Model",
        processor_class=Deimv2QModel.loader.processor_class,
        checkpoint_key_for_load=feature_key,
    )
    checkpoint_key_for_load = staticmethod(feature_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
