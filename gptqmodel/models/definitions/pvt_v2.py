# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the final PVTv2 encoder stage."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.pvt_v2.checkpoint import checkpoint_key
from .segformer import SegformerQModel


class PvtV2QModel(SegformerQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.pvt_v2.configuration.PvtV2Config",
        model_class="gptqmodel.models.ports.pvt_v2.modeling.PvtV2ForImageClassification",
        processor_class="gptqmodel.models.ports.swin.processing.SwinProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.IMAGE_CLASSIFICATION]
    lm_head = "classifier"


class PvtV2FeaturesQModel(PvtV2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(PvtV2QModel.loader, model_class="gptqmodel.models.ports.pvt_v2.modeling.PvtV2Model")
    modality = []
    lm_head = "encoder.stages.3.norm"


class PvtV2BackboneQModel(PvtV2FeaturesQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(PvtV2QModel.loader, model_class="gptqmodel.models.ports.pvt_v2.modeling.PvtV2Backbone")


def pvt_v2_definition(architectures):
    if architectures and list(architectures) == ["PvtV2Backbone"]:
        return PvtV2BackboneQModel
    if architectures and list(architectures) == ["PvtV2Model"]:
        return PvtV2FeaturesQModel
    if architectures and list(architectures) != ["PvtV2ForImageClassification"]:
        raise ValueError(f"Unsupported PVTv2 architecture: {architectures}")
    return PvtV2QModel
