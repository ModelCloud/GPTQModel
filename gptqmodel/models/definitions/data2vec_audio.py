# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the six Transformer linears per Data2Vec Audio block."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.wav2vec2.checkpoint import checkpoint_key, encoder_checkpoint_key
from .wav2vec2 import Wav2Vec2ClassificationQModel, Wav2Vec2CTCQModel, Wav2Vec2EncoderQModel


class Data2VecAudioCTCQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.data2vec_audio.configuration.Data2VecAudioConfig",
        model_class="gptqmodel.models.ports.data2vec_audio.modeling.Data2VecAudioForCTC",
        processor_class="gptqmodel.models.ports.data2vec_audio.processing.Data2VecAudioProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    module_tree = ["data2vec_audio", *Wav2Vec2CTCQModel.module_tree[1:]]


def audio_encoder_key(name):
    return encoder_checkpoint_key(name, prefix="data2vec_audio")


class Data2VecAudioEncoderQModel(Wav2Vec2EncoderQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.data2vec_audio.configuration.Data2VecAudioConfig",
        model_class="gptqmodel.models.ports.data2vec_audio.modeling.Data2VecAudioModel",
        processor_class="gptqmodel.models.ports.wav2vec2.processing.Wav2Vec2AudioProcessor",
        checkpoint_key_for_load=audio_encoder_key,
    )
    checkpoint_key_for_load = staticmethod(audio_encoder_key)
    checkpoint_key_for_lazy_load = staticmethod(audio_encoder_key)


class Data2VecAudioClassificationQModel(Wav2Vec2ClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Wav2Vec2ClassificationQModel.loader,
        config_class=Data2VecAudioCTCQModel.loader.config_class,
        model_class="gptqmodel.models.ports.data2vec_audio.modeling.Data2VecAudioForSequenceClassification",
    )
    module_tree = Data2VecAudioCTCQModel.module_tree


class Data2VecAudioFrameQModel(Data2VecAudioClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Data2VecAudioClassificationQModel.loader,
        model_class="gptqmodel.models.ports.data2vec_audio.modeling.Data2VecAudioForAudioFrameClassification",
    )


class Data2VecAudioXVectorQModel(Data2VecAudioClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = replace(
        Data2VecAudioClassificationQModel.loader,
        model_class="gptqmodel.models.ports.data2vec_audio.modeling.Data2VecAudioForXVector",
    )


def data2vec_audio_definition(architectures):
    if architectures and list(architectures) == ["Data2VecAudioForXVector"]:
        return Data2VecAudioXVectorQModel
    if architectures and list(architectures) == ["Data2VecAudioForAudioFrameClassification"]:
        return Data2VecAudioFrameQModel
    if architectures and list(architectures) == ["Data2VecAudioForSequenceClassification"]:
        return Data2VecAudioClassificationQModel
    if "Data2VecAudioModel" in (architectures or ()):
        return Data2VecAudioEncoderQModel
    return Data2VecAudioCTCQModel
