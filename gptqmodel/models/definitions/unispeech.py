# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Plain GPTQ and AWQ for the six UniSpeech encoder linears in each layer."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.wav2vec2.checkpoint import checkpoint_key, encoder_checkpoint_key
from .wav2vec2 import Wav2Vec2ClassificationQModel, Wav2Vec2CTCQModel, Wav2Vec2EncoderQModel


class UniSpeechCTCQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.unispeech.configuration.UniSpeechConfig",
        model_class="gptqmodel.models.ports.unispeech.modeling.UniSpeechForCTC",
        processor_class="gptqmodel.models.ports.unispeech.processing.UniSpeechProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    module_tree = ["unispeech", *Wav2Vec2CTCQModel.module_tree[1:]]


class UniSpeechClassificationQModel(Wav2Vec2ClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2ClassificationQModel.loader,
        config_class=UniSpeechCTCQModel.loader.config_class,
        model_class="gptqmodel.models.ports.unispeech.modeling.UniSpeechForSequenceClassification",
    )
    module_tree = UniSpeechCTCQModel.module_tree


def _encoder_key(name):
    return encoder_checkpoint_key(name, prefix="unispeech")


class UniSpeechEncoderQModel(Wav2Vec2EncoderQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2EncoderQModel.loader,
        config_class=UniSpeechCTCQModel.loader.config_class,
        model_class="gptqmodel.models.ports.unispeech.modeling.UniSpeechModel",
        checkpoint_key_for_load=_encoder_key,
    )
    checkpoint_key_for_load = staticmethod(_encoder_key)
    checkpoint_key_for_lazy_load = staticmethod(_encoder_key)


def unispeech_definition(architectures):
    if tuple(architectures or ()) == ("UniSpeechModel",):
        return UniSpeechEncoderQModel
    if tuple(architectures or ()) == ("UniSpeechForSequenceClassification",):
        return UniSpeechClassificationQModel
    return UniSpeechCTCQModel
