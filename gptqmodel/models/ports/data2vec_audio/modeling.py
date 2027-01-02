# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Data2Vec Audio with stacked grouped positional convolutions."""

from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import Objective

from ..wav2vec2.modeling import (
    Wav2Vec2Encoder,
    Wav2Vec2ForAudioFrameClassification,
    Wav2Vec2ForCTC,
    Wav2Vec2ForSequenceClassification,
    Wav2Vec2Model,
)
from ..wav2vec2.xvector import XVectorModel
from .configuration import Data2VecAudioConfig


class Data2VecAudioPositionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        channels, kernel = config.hidden_size, config.position_kernel
        self.conv = nn.Conv1d(channels, channels, kernel, groups=config.position_groups, padding=kernel // 2)
        self.layernorm = nn.LayerNorm(channels, elementwise_affine=False)
        self.activation = ACT2FN[config.feat_extract_activation]
        self.trim = 1 - kernel % 2

    def forward(self, state):
        state = self.conv(state)
        if self.trim:
            state = state[..., :-self.trim]
        return self.activation(self.layernorm(state.transpose(1, 2)).transpose(1, 2))


class Data2VecAudioPositionEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(Data2VecAudioPositionLayer(config) for _ in range(config.position_depth))

    def forward(self, state):
        state = state.transpose(1, 2)
        for layer in self.layers:
            state = layer(state)
        return state.transpose(1, 2)


class Data2VecAudioEncoder(Wav2Vec2Encoder):
    config_class = Data2VecAudioConfig
    position_embedding_class = Data2VecAudioPositionEmbedding


class Data2VecAudioModel(Wav2Vec2Model):
    config_class = Data2VecAudioConfig
    encoder_class = Data2VecAudioEncoder


class Data2VecAudioForCTC(Wav2Vec2ForCTC):
    objective = Objective.CTC
    config_class = Data2VecAudioConfig
    base_model_prefix = "data2vec_audio"
    acoustic_model_class = Data2VecAudioModel


class Data2VecAudioForSequenceClassification(Wav2Vec2ForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = Data2VecAudioConfig
    base_model_prefix = "data2vec_audio"
    acoustic_model_class = Data2VecAudioModel


class Data2VecAudioForAudioFrameClassification(Wav2Vec2ForAudioFrameClassification):
    config_class = Data2VecAudioConfig
    base_model_prefix = "data2vec_audio"
    acoustic_model_class = Data2VecAudioModel


class Data2VecAudioForXVector(XVectorModel):
    config_class = Data2VecAudioConfig
    base_model_prefix = "data2vec_audio"
    acoustic_model_class = Data2VecAudioModel
