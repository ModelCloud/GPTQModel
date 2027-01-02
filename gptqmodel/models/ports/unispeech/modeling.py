# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""UniSpeech encoder, frame decoder and utterance classifier."""

from gptqmodel_torch.execution_traits import Objective

from ..wav2vec2.modeling import Wav2Vec2ForCTC, Wav2Vec2ForSequenceClassification, Wav2Vec2Model
from .configuration import UniSpeechConfig


class UniSpeechModel(Wav2Vec2Model):
    config_class = UniSpeechConfig


class UniSpeechForCTC(Wav2Vec2ForCTC):
    objective = Objective.CTC
    config_class = UniSpeechConfig
    base_model_prefix = "unispeech"
    acoustic_model_class = UniSpeechModel


class UniSpeechForSequenceClassification(Wav2Vec2ForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = UniSpeechConfig
    base_model_prefix = "unispeech"
    acoustic_model_class = UniSpeechModel
