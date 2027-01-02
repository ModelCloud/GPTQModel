# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""UniSpeech-SAT transcription, diarization and speaker embeddings."""

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.execution_traits import Objective

from ..wav2vec2.modeling import (
    Wav2Vec2ForAudioFrameClassification,
    Wav2Vec2ForCTC,
    Wav2Vec2ForSequenceClassification,
    Wav2Vec2Model,
)
from ..wav2vec2.xvector import XVectorModel
from .configuration import UniSpeechSatConfig


class UniSpeechSatModel(Wav2Vec2Model):
    config_class = UniSpeechSatConfig


class UniSpeechSatForCTC(Wav2Vec2ForCTC):
    objective = Objective.CTC
    config_class = UniSpeechSatConfig
    base_model_prefix = "unispeech_sat"
    acoustic_model_class = UniSpeechSatModel


class UniSpeechSatForXVector(XVectorModel):
    config_class = UniSpeechSatConfig
    base_model_prefix = "unispeech_sat"
    acoustic_model_class = UniSpeechSatModel
    attn_features = XVectorModel.attn_features | {FEATURE.ATTN_SDPA}
    no_split_modules = ["Wav2Vec2EncoderLayer"]


class UniSpeechSatForAudioFrameClassification(Wav2Vec2ForAudioFrameClassification):
    config_class = UniSpeechSatConfig
    base_model_prefix = "unispeech_sat"
    acoustic_model_class = UniSpeechSatModel


class UniSpeechSatForSequenceClassification(Wav2Vec2ForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = UniSpeechSatConfig
    base_model_prefix = "unispeech_sat"
    acoustic_model_class = UniSpeechSatModel
