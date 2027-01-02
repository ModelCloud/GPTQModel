# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""WavLM acoustic models with content-conditioned relative bias."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.execution_traits import Objective

from ..runtime import OutputRecorder
from ..runtime import initialization as init
from ..runtime.attention import create_position_bias_mask
from ..t5.modeling import T5RelativeAttnBias
from ..wav2vec2.modeling import (
    Wav2Vec2Encoder,
    Wav2Vec2EncoderLayer,
    Wav2Vec2ForAudioFrameClassification,
    Wav2Vec2ForCTC,
    Wav2Vec2ForSequenceClassification,
    Wav2Vec2Model,
    Wav2Vec2PositionEmbedding,
)
from ..wav2vec2.xvector import XVectorModel
from .configuration import WavLMConfig


class WavLMRelativePositionGate(nn.Module):
    def __init__(self, heads, head_dim):
        super().__init__()
        self.projection = nn.Linear(head_dim, 8)
        self.scale = nn.Parameter(torch.ones(1, heads, 1, 1))

    def forward(self, heads):
        logits = self.projection(heads).unflatten(-1, (2, 4)).sum(-1)
        update, reset = logits.sigmoid().split(1, dim=-1)
        return 2 + update * (reset * self.scale - 1)


class WavLMQueryKeyValue(nn.Linear):
    def forward(self, state):
        # The source multi-head attention adds these biases after projection.
        # Preserve that rounding while keeping the quantization input batch-first.
        return F.linear(state, self.weight) + self.bias


class WavLMAttn(nn.Module):
    def __init__(self, width, heads, dropout, *, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.attn_heads = heads
        self.head_dim, remainder = divmod(width, heads)
        if remainder:
            raise ValueError("Attention heads must divide the embedding width")
        self.scaling = self.head_dim ** -0.5
        self.dropout = dropout
        self.q = WavLMQueryKeyValue(width, width)
        self.k = WavLMQueryKeyValue(width, width)
        self.v = WavLMQueryKeyValue(width, width)
        self.out = nn.Linear(width, width)
        self.relative_position_gate = WavLMRelativePositionGate(self.attn_heads, self.head_dim)

    def forward(self, hidden_states, attention_mask=None, *, relative_bias, **kwargs):
        batch, frames, width = hidden_states.shape

        def split_heads(projected):
            return projected.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

        query = split_heads(self.q(hidden_states))
        key = split_heads(self.k(hidden_states))
        value = split_heads(self.v(hidden_states))
        gates = self.relative_position_gate(split_heads(hidden_states))
        bias = relative_bias.to(gates) * gates
        bias = create_position_bias_mask(bias, attention_mask, False, query, key)
        scores = torch.baddbmm(
            bias.flatten(0, 1),
            (query * self.scaling).flatten(0, 1),
            key.flatten(0, 1).transpose(-2, -1),
        )
        weights = F.dropout(scores.softmax(-1), p=self.dropout, training=self.training)
        context = torch.bmm(weights, value.flatten(0, 1))
        context = context.reshape(batch, self.attn_heads, frames, self.head_dim)
        output = self.out(context.transpose(1, 2).reshape(batch, frames, width))
        # The released interface repeats the head-average for each attention head.
        weights = weights.reshape(batch, self.attn_heads, frames, frames).mean(1, keepdim=True)
        return output, weights.expand(-1, self.attn_heads, -1, -1)


class WavLMPositionEmbedding(Wav2Vec2PositionEmbedding):
    def __init__(self, config):
        super().__init__(config)
        self.relative_attn_bias = T5RelativeAttnBias(config)

    def attn_bias(self, frames):
        positions = torch.arange(frames, device=self.relative_attn_bias.weight.device)
        return self.relative_attn_bias(positions, positions, consecutive=True)


class WavLMEncoderLayer(Wav2Vec2EncoderLayer):
    attn_class = WavLMAttn


class WavLMEncoder(Wav2Vec2Encoder):
    config_class = WavLMConfig
    position_embedding_class = WavLMPositionEmbedding
    layer_class = WavLMEncoderLayer
    attn_features = Wav2Vec2Encoder.attn_features - {FEATURE.ATTN_SDPA}
    _can_record_outputs = {
        "hidden_states": WavLMEncoderLayer,
        "attentions": OutputRecorder(WavLMAttn, index=1, layer_name="self_attn"),
    }

    def _init_weights(self, module):
        if isinstance(module, WavLMRelativePositionGate):
            init.ones_(module.scale)
        else:
            super()._init_weights(module)

    def _attn_inputs(self, state, attention_mask):
        inputs = super()._attn_inputs(state, attention_mask)
        inputs["relative_bias"] = self.position_embedding.attn_bias(state.size(1))
        return inputs


class WavLMModel(Wav2Vec2Model):
    config_class = WavLMConfig
    encoder_class = WavLMEncoder
    attn_features = Wav2Vec2Model.attn_features - {FEATURE.ATTN_SDPA}


class WavLMForCTC(Wav2Vec2ForCTC):
    objective = Objective.CTC
    config_class = WavLMConfig
    base_model_prefix = "wavlm"
    acoustic_model_class = WavLMModel
    attn_features = Wav2Vec2ForCTC.attn_features - {FEATURE.ATTN_SDPA}
    no_split_modules = ["WavLMEncoderLayer"]


class WavLMForXVector(XVectorModel):
    config_class = WavLMConfig
    base_model_prefix = "wavlm"
    acoustic_model_class = WavLMModel
    attn_features = XVectorModel.attn_features - {FEATURE.ATTN_SDPA}
    no_split_modules = ["WavLMEncoderLayer"]


class WavLMForSequenceClassification(Wav2Vec2ForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = WavLMConfig
    base_model_prefix = "wavlm"
    acoustic_model_class = WavLMModel
    attn_features = Wav2Vec2ForSequenceClassification.attn_features - {FEATURE.ATTN_SDPA}
    no_split_modules = ["WavLMEncoderLayer"]


class WavLMForAudioFrameClassification(Wav2Vec2ForAudioFrameClassification):
    config_class = WavLMConfig
    base_model_prefix = "wavlm"
    acoustic_model_class = WavLMModel
    attn_features = Wav2Vec2ForAudioFrameClassification.attn_features - {FEATURE.ATTN_SDPA}
    no_split_modules = ["WavLMEncoderLayer"]
