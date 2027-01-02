# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Disentangled relative attention on the shared squeezed acoustic encoder."""

import math

import torch
from torch import nn

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.attention import encoder_eager_attn
from gptqmodel_torch.execution_traits import Objective

from ..runtime import OutputRecorder, create_bidirectional_padding_mask
from ..sew.modeling import SEWEncoder, SEWForCTC, SEWModel, SEWPositionEmbedding
from ..wav2vec2.modeling import Wav2Vec2EncoderLayer, Wav2Vec2ForSequenceClassification
from .checkpoint import normalize_checkpoint_state_dict
from .configuration import SEWDConfig


def relative_distances(length, buckets, max_distance, *, device):
    # Bucket the signed distance axis before expanding query-key pairs.
    offsets = torch.arange(1 - length, length, device=device)
    if buckets > 0:
        midpoint = buckets // 2
        distance = offsets.abs()
        log_range = torch.tensor((max_distance - 1) / midpoint, device=device, dtype=torch.float32).log()
        outside = (distance.clamp_min(midpoint) / midpoint).log() / log_range
        compressed = (outside * (midpoint - 1)).ceil().long() + midpoint
        offsets = torch.where(distance <= midpoint, offsets, offsets.sign() * compressed)
    positions = torch.arange(length, device=device)
    return offsets[positions[:, None] - positions[None, :] + length - 1][None, None]


class SEWDPositionEmbedding(SEWPositionEmbedding):
    def __init__(self, config):
        super().__init__(config)
        self.relative_embedding = (
            nn.Embedding(2 * config.relative_span, config.hidden_size) if config.relative_attention else None
        )
        self.relative_layernorm = (
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            if config.relative_attention and config.normalize_relative_embeddings else nn.Identity()
        )


class SEWDAttn(nn.Module):
    def __init__(self, width, heads, dropout, *, config, layer_idx):
        super().__init__()
        self.attn_heads = heads
        self.head_dim, remainder = divmod(width, heads)
        if remainder:
            raise ValueError("SEW-D attention heads must divide the hidden width")
        self.span = config.relative_span
        self.scale = math.sqrt(self.head_dim * (1 + config.content_to_position + config.position_to_content))
        self.dropout = dropout
        self.position_dropout = nn.Dropout(config.activation_dropout)
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        dedicated = config.relative_attention and not config.share_att_key
        self.q_position = nn.Linear(width, width) if dedicated and config.position_to_content else None
        self.k_position = nn.Linear(width, width) if dedicated and config.content_to_position else None
        self.c2p = config.content_to_position
        self.p2c = config.position_to_content
        self.use_position_bias = config.relative_attention and (self.c2p or self.p2c)

    def split_heads(self, state):
        return state.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

    def position_bias(self, query, key, embedding, offsets, scale):
        position = self.position_dropout(embedding)
        shape = (*query.shape[:2], query.size(-2), key.size(-2))
        bias = 0
        if self.c2p:
            position_key = self.split_heads((self.k if self.k_position is None else self.k_position)(position))
            index = (self.span + offsets).clamp(0, 2 * self.span - 1).expand(shape)
            bias = (query @ position_key.transpose(-1, -2)).gather(-1, index) / scale
        if self.p2c:
            position_query = self.split_heads((self.q if self.q_position is None else self.q_position)(position))
            index = (self.span - offsets).clamp(0, 2 * self.span - 1).expand(shape)
            rows = (key @ position_query.transpose(-1, -2)).gather(-1, index)
            bias = bias + rows.transpose(-1, -2) / scale
        return bias

    def forward(self, state, attention_mask=None, *, relative_embedding=None, relative_positions=None, **kwargs):
        query = self.split_heads(self.q(state))
        key = self.split_heads(self.k(state))
        value = self.split_heads(self.v(state))
        scale = query.new_tensor(self.scale, dtype=torch.float32).to(query.dtype)
        bias = None
        if self.use_position_bias:
            if relative_embedding is None or relative_positions is None:
                raise ValueError("SEW-D attention requires the encoder's relative embeddings and positions")
            bias = self.position_bias(query, key, relative_embedding, relative_positions, scale)
        fully_masked = None
        if attention_mask is not None:
            blocked = ~attention_mask if attention_mask.dtype == torch.bool else attention_mask < 0
            fully_masked = blocked.all(-1, keepdim=True)
            if bias is None:
                bias = torch.zeros_like(blocked, dtype=query.dtype)
            bias = bias.masked_fill(blocked & ~fully_masked, float("-inf"))
        context, weights = encoder_eager_attn(self, query, key / scale, value, bias, 1.0, self.dropout)
        if fully_masked is not None:
            context = context.masked_fill(fully_masked.transpose(1, 2), 0)
            weights = weights.masked_fill(fully_masked, 0)
        return self.out(context.flatten(-2)), weights


class SEWDEncoderLayer(Wav2Vec2EncoderLayer):
    attn_class = SEWDAttn


class SEWDEncoder(SEWEncoder):
    config_class = SEWDConfig
    position_embedding_class = SEWDPositionEmbedding
    layer_class = SEWDEncoderLayer
    has_input_transform = False
    attn_features = SEWEncoder.attn_features - {FEATURE.ATTN_SDPA}
    _can_record_outputs = {
        "hidden_states": SEWDEncoderLayer,
        "attentions": OutputRecorder(SEWDAttn, index=1, layer_name="self_attn"),
    }

    def _attn_inputs(self, state, attention_mask):
        inputs = {"attention_mask": create_bidirectional_padding_mask(self.config, state, attention_mask)}
        if self.config.relative_attention:
            positions = self.position_embedding
            # The leading singleton keeps model-owned context broadcastable across replay chunks.
            inputs["relative_embedding"] = positions.relative_layernorm(positions.relative_embedding.weight).unsqueeze(0)
            inputs["relative_positions"] = relative_distances(
                state.size(1), self.config.position_buckets, self.config.max_relative_positions, device=state.device,
            )
        return inputs

    def _encode_layers(self, state, attn_inputs, **kwargs):
        for layer in self.layers:
            state = layer(state, **attn_inputs, **kwargs)
        return state


class SEWDModel(SEWModel):
    config_class = SEWDConfig
    encoder_class = SEWDEncoder
    attn_features = SEWModel.attn_features - {FEATURE.ATTN_SDPA}


class SEWDForCTC(SEWForCTC):
    objective = Objective.CTC
    config_class = SEWDConfig
    base_model_prefix = "sew_d"
    acoustic_model_class = SEWDModel
    attn_features = SEWForCTC.attn_features - {FEATURE.ATTN_SDPA}
    no_split_modules = ["SEWDEncoderLayer"]
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state_dict)


class SEWDForSequenceClassification(Wav2Vec2ForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = SEWDConfig
    base_model_prefix = "sew_d"
    acoustic_model_class = SEWDModel
    attn_features = SEWDModel.attn_features
    no_split_modules = ["SEWDEncoderLayer"]
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state_dict)
