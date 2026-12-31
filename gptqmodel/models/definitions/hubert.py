# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Plain GPTQ and AWQ for the six HuBERT encoder linears in each layer."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.wav2vec2.checkpoint import checkpoint_key
from .wav2vec2 import Wav2Vec2ClassificationQModel, Wav2Vec2CTCQModel


class HubertCTCQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.hubert.configuration.HubertConfig",
        model_class="gptqmodel.models.ports.hubert.modeling.HubertForCTC",
        processor_class="gptqmodel.models.ports.hubert.processing.HubertProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    module_tree = ["hubert", *Wav2Vec2CTCQModel.module_tree[1:]]


class HubertClassificationQModel(Wav2Vec2ClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2ClassificationQModel.loader,
        config_class=HubertCTCQModel.loader.config_class,
        model_class="gptqmodel.models.ports.hubert.modeling.HubertForSequenceClassification",
    )
    module_tree = HubertCTCQModel.module_tree


def hubert_definition(architectures):
    if architectures and list(architectures) == ["HubertForSequenceClassification"]:
        return HubertClassificationQModel
    return HubertCTCQModel
