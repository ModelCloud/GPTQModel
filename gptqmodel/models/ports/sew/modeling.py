# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Convolutional CTC encoder with a strided Transformer sequence."""

from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import Objective

from ..runtime import BaseModelOutput, capture_outputs, merge_with_config_defaults
from ..wav2vec2.modeling import (
    Wav2Vec2Encoder,
    Wav2Vec2FeatureProjection,
    Wav2Vec2ForCTC,
    Wav2Vec2ForSequenceClassification,
    Wav2Vec2Model,
    Wav2Vec2PositionEmbedding,
)
from .configuration import SEWConfig


class SEWFeatureProjection(Wav2Vec2FeatureProjection):
    project_equal_width = False


class SEWPositionEmbedding(Wav2Vec2PositionEmbedding):
    def __init__(self, config):
        super().__init__(config, stride=config.squeeze_factor)


class SEWEncoder(Wav2Vec2Encoder):
    config_class = SEWConfig
    position_embedding_class = SEWPositionEmbedding

    def __init__(self, config):
        super().__init__(config)
        self.upsample = nn.Linear(config.hidden_size, config.hidden_size * config.squeeze_factor)
        self.upsample_activation = ACT2FN[config.feat_extract_activation]
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, state, attention_mask=None, **kwargs):
        factor = self.config.squeeze_factor
        batch, frames, width = state.shape
        windows = frames // factor
        if not windows:
            raise ValueError(f"SEW requires at least {factor} convolutional feature frames")

        if attention_mask is not None:
            state = state.masked_fill(~attention_mask[:, :, None], 0)
            attention_mask = attention_mask[:, : windows * factor].unflatten(1, (windows, factor)).any(dim=-1)
        positions = self.position_embedding(state)
        pooled = F.avg_pool1d(state.transpose(1, 2), kernel_size=factor).transpose(1, 2)
        state = pooled + positions[:, :windows]
        attn_inputs = self._attn_inputs(state, attention_mask)
        state = self._encode_layers(self.dropout(self.layernorm(state)), attn_inputs, **kwargs)
        restored = self.upsample_activation(self.upsample(state)).reshape(batch, windows * factor, width)
        return BaseModelOutput(last_hidden_state=F.pad(restored, (0, 0, 0, frames % factor)))


class SEWModel(Wav2Vec2Model):
    return_extract_features = False
    config_class = SEWConfig
    encoder_class = SEWEncoder
    feature_projection_class = SEWFeatureProjection


class SEWForCTC(Wav2Vec2ForCTC):
    objective = Objective.CTC
    config_class = SEWConfig
    base_model_prefix = "sew"
    acoustic_model_class = SEWModel


class SEWForSequenceClassification(Wav2Vec2ForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = SEWConfig
    base_model_prefix = "sew"
    acoustic_model_class = SEWModel
