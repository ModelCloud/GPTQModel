# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""HuBERT CTC and sequence classification with the shared acoustic encoder."""

from gptqmodel_torch.execution_traits import Objective

from ..wav2vec2.modeling import Wav2Vec2ForCTC, Wav2Vec2ForSequenceClassification, Wav2Vec2Model
from .configuration import HubertConfig


class HubertModel(Wav2Vec2Model):
    return_extract_features = False
    config_class = HubertConfig


class HubertForCTC(Wav2Vec2ForCTC):
    objective = Objective.CTC
    config_class = HubertConfig
    base_model_prefix = "hubert"
    acoustic_model_class = HubertModel


class HubertForSequenceClassification(Wav2Vec2ForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = HubertConfig
    base_model_prefix = "hubert"
    acoustic_model_class = HubertModel
