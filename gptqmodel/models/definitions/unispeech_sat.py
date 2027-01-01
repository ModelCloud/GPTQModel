# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Plain GPTQ and AWQ for UniSpeech-SAT encoder projections."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.wav2vec2.checkpoint import checkpoint_key, encoder_checkpoint_key
from .wav2vec2 import Wav2Vec2CTCQModel, Wav2Vec2EncoderQModel


class UniSpeechSatCTCQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.unispeech_sat.configuration.UniSpeechSatConfig",
        model_class="gptqmodel.models.ports.unispeech_sat.modeling.UniSpeechSatForCTC",
        processor_class="gptqmodel.models.ports.unispeech_sat.processing.UniSpeechSatProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    module_tree = ["unispeech_sat", *Wav2Vec2CTCQModel.module_tree[1:]]


class UniSpeechSatXVectorQModel(UniSpeechSatCTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=UniSpeechSatCTCQModel.loader.config_class,
        model_class="gptqmodel.models.ports.unispeech_sat.modeling.UniSpeechSatForXVector",
        processor_class="gptqmodel.models.ports.wav2vec2.processing.Wav2Vec2AudioProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_tokenizer = False
    modality = []
    lm_head = "classifier"


class UniSpeechSatFrameClassificationQModel(UniSpeechSatXVectorQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        UniSpeechSatXVectorQModel.loader,
        model_class="gptqmodel.models.ports.unispeech_sat.modeling.UniSpeechSatForAudioFrameClassification",
    )


class UniSpeechSatSequenceClassificationQModel(UniSpeechSatXVectorQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        UniSpeechSatXVectorQModel.loader,
        model_class="gptqmodel.models.ports.unispeech_sat.modeling.UniSpeechSatForSequenceClassification",
    )


def _encoder_key(name):
    return encoder_checkpoint_key(name, prefix="unispeech_sat")


class UniSpeechSatEncoderQModel(Wav2Vec2EncoderQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2EncoderQModel.loader,
        config_class=UniSpeechSatCTCQModel.loader.config_class,
        model_class="gptqmodel.models.ports.unispeech_sat.modeling.UniSpeechSatModel",
        checkpoint_key_for_load=_encoder_key,
    )
    checkpoint_key_for_load = staticmethod(_encoder_key)
    checkpoint_key_for_lazy_load = staticmethod(_encoder_key)


def unispeech_sat_definition(architectures):
    names = tuple(architectures or ())
    if names == ("UniSpeechSatModel",):
        return UniSpeechSatEncoderQModel
    if names == ("UniSpeechSatForSequenceClassification",):
        return UniSpeechSatSequenceClassificationQModel
    if names == ("UniSpeechSatForAudioFrameClassification",):
        return UniSpeechSatFrameClassificationQModel
    if names == ("UniSpeechSatForXVector",):
        return UniSpeechSatXVectorQModel
    return UniSpeechSatCTCQModel
