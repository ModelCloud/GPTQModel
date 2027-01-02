# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pack RT-DETRv2 projections using the shared intra-scale encoder plan."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.rt_detr_v2.checkpoint import base_checkpoint_key, checkpoint_key
from .d_fine import DFineQModel


class RTDetrV2QModel(DFineQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.rt_detr_v2.configuration.RTDetrV2Config",
        model_class="gptqmodel.models.ports.rt_detr_v2.modeling.RTDetrV2ForObjectDetection",
        processor_class="gptqmodel.models.ports.rt_detr_v2.processing.RTDetrV2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)


class RTDetrQModel(RTDetrV2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.rt_detr_v2.configuration.RTDetrConfig",
        model_class="gptqmodel.models.ports.rt_detr_v2.modeling.RTDetrForObjectDetection",
        processor_class="gptqmodel.models.ports.rt_detr_v2.processing.RTDetrV2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )


class RTDetrV2FeaturesQModel(RTDetrV2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        RTDetrV2QModel.loader,
        model_class="gptqmodel.models.ports.rt_detr_v2.modeling.RTDetrV2Model",
        checkpoint_key_for_load=base_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(base_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
