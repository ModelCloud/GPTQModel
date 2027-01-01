# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""UniSpeech encoder, frame decoder and utterance classifier."""

from ..wav2vec2.modeling import Wav2Vec2ForCTC, Wav2Vec2ForSequenceClassification, Wav2Vec2Model
from .configuration import UniSpeechConfig


class UniSpeechModel(Wav2Vec2Model):
    config_class = UniSpeechConfig


class UniSpeechForCTC(Wav2Vec2ForCTC):
    config_class = UniSpeechConfig
    base_model_prefix = "unispeech"
    acoustic_model_class = UniSpeechModel


class UniSpeechForSequenceClassification(Wav2Vec2ForSequenceClassification):
    config_class = UniSpeechConfig
    base_model_prefix = "unispeech"
    acoustic_model_class = UniSpeechModel
