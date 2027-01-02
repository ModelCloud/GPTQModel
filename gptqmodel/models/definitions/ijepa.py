# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import DecoderCheckpointLoader
from ..ports.ijepa.checkpoint import classifier_key
from ..ports.vit_msn.checkpoint import checkpoint_key
from .vit_msn import ViTMSNQModel


class IJepaQModel(ViTMSNQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.ijepa.configuration.IJepaConfig",
        model_class="gptqmodel.models.ports.ijepa.modeling.IJepaModel",
        processor_class="gptqmodel.models.ports.vit.processing.ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )


class IJepaClassificationQModel(IJepaQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        IJepaQModel.loader,
        model_class="gptqmodel.models.ports.ijepa.modeling.IJepaForImageClassification",
        checkpoint_key_for_load=classifier_key,
    )
    checkpoint_key_for_load = staticmethod(classifier_key)
    checkpoint_key_for_lazy_load = staticmethod(classifier_key)
    modality = [MODALITY.IMAGE_CLASSIFICATION]
    lm_head = "classifier"


def ijepa_definition(architectures):
    if architectures == ["IJepaForImageClassification"]:
        return IJepaClassificationQModel
    return IJepaQModel
