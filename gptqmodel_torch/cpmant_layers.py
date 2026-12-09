# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPM-Ant prefix and decoder layers shared by dense and packed inference."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import split_heads
from .llama_layers import LlamaRMSNorm


class SegmentPositionBias(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.buckets = config.position_bias_num_buckets
        self.max_distance = config.position_bias_max_distance
        self.segments = config.segment_types
        self.relative_attention_bias = nn.Parameter(
            torch.empty(self.buckets + self.segments**2, config.num_attention_heads)
        )
        nn.init.normal_(self.relative_attention_bias, std=config.init_std)

    def forward(self, segments, past):
        positions = torch.arange(segments.size(1), device=segments.device)
        distance = positions - positions[past:, None]
        magnitude = distance.abs()
        half = self.buckets // 2
        exact = half // 2
        log_offset = (magnitude.clamp_min(exact).float() / exact).log()
        scaled = log_offset * (half - exact) / math.log(self.max_distance / exact)
        far = (exact + scaled.long()).clamp_max(half - 1)
        within_segment = torch.where(magnitude < exact, magnitude, far) + half * (distance > 0)
        query = segments[:, past:, None]
        key = segments[:, None, :]
        between_segments = self.buckets + query * self.segments + key
        indices = torch.where(query == key, within_segment, between_segments)
        return F.embedding(indices, self.relative_attention_bias).movedim(-1, 1)


class CpmAntAttention(nn.Module):
    def __init__(self, config, index, linear):
        super().__init__()
        self.index = index
        self.dim_head = config.dim_head
        width = config.hidden_size
        attention_width = config.num_attention_heads * self.dim_head
        self.project_q = linear(width, attention_width, bias=False)
        self.project_k = linear(width, attention_width, bias=False)
        self.project_v = linear(width, attention_width, bias=False)
        self.attention_out = linear(attention_width, width, bias=False)
        self.dropout = nn.Dropout(config.dropout_p)

    def forward(self, hidden, attention_mask, position_bias, cache=None):
        q, k, v = (
            split_heads(projection(hidden), self.dim_head).transpose(1, 2)
            for projection in (self.project_q, self.project_k, self.project_v)
        )
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        excluded = ~attention_mask[:, None]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dim_head) + position_bias
        weights = scores.masked_fill(excluded, float("-inf")).softmax(-1).masked_fill(excluded, 0.0)
        context = self.dropout(weights) @ v
        return self.attention_out(context.transpose(1, 2).flatten(2)), weights


class CpmAntLayer(nn.Module):
    def __init__(self, config, index, linear=nn.Linear):
        super().__init__()
        width, inner = config.hidden_size, config.dim_ff
        self.self_att = nn.Module()
        self.self_att.layernorm_before_attention = LlamaRMSNorm(width, config.eps)
        self.self_att.self_attention = CpmAntAttention(config, index, linear)
        self.ffn = nn.Module()
        self.ffn.layernorm_before_ffn = LlamaRMSNorm(width, config.eps)
        self.ffn.ffn = nn.Module()
        self.ffn.ffn.w_in = nn.Module()
        self.ffn.ffn.w_in.w_0 = linear(width, inner, bias=False)
        self.ffn.ffn.w_in.w_1 = linear(width, inner, bias=False)
        self.ffn.ffn.w_out = linear(inner, width, bias=False)
        self.dropout = nn.Dropout(config.dropout_p)

    def forward(self, hidden_states, attention_mask=None, position_bias=None, cache=None, **kwargs):
        projected = self.self_att.layernorm_before_attention(hidden_states)
        attention, _ = self.self_att.self_attention(
            projected, attention_mask, position_bias, cache,
        )
        hidden = hidden_states + self.dropout(attention)
        normalized = self.ffn.layernorm_before_ffn(hidden)
        ffn = self.ffn.ffn
        gated = F.gelu(ffn.w_in.w_0(normalized)) * ffn.w_in.w_1(normalized)
        return hidden + self.dropout(ffn.w_out(self.dropout(gated)))


def build_backbone(backbone, config, layer_factory):
    width = config.hidden_size
    backbone.encoder = nn.Module()
    backbone.encoder.layers = nn.ModuleList(layer_factory(config, i) for i in range(config.num_hidden_layers))
    backbone.encoder.output_layernorm = LlamaRMSNorm(width, config.eps)
    backbone.segment_embedding = nn.Embedding(config.segment_types, width)
    backbone.input_embedding = nn.Embedding(config.vocab_size + config.prompt_types * config.prompt_length, width)
    backbone.position_bias = SegmentPositionBias(config)


def prompt_inputs(backbone, input_ids, config, past):
    prompt_length = config.prompt_length
    batch, length = input_ids.shape
    text_positions = torch.arange(length, device=input_ids.device)
    prompt = config.vocab_size + 2 * prompt_length + torch.arange(prompt_length, device=input_ids.device)
    tokens = torch.cat((prompt.expand(batch, -1), input_ids), dim=-1)
    pad = input_ids == 0
    segments = torch.cat((input_ids.new_zeros(batch, prompt_length), 2 * ~pad), dim=-1)
    valid_text = text_positions >= pad.sum(-1, keepdim=True)
    valid = torch.cat((valid_text.new_ones(batch, prompt_length), valid_text), dim=-1)
    allowed = valid[:, past:, None] & valid[:, None, :]
    hidden = backbone.input_embedding(tokens[:, past:]) + backbone.segment_embedding(segments[:, past:])
    return hidden, allowed, backbone.position_bias(segments, past)


def decode(backbone, input_ids, config, cache):
    past = cache.get_seq_length() if cache is not None else 0
    hidden, allowed, bias = prompt_inputs(backbone, input_ids, config, past)
    for layer in backbone.encoder.layers:
        hidden = layer(hidden, attention_mask=allowed, position_bias=bias, cache=cache)
    hidden = backbone.encoder.output_layernorm(hidden)
    return hidden if past else hidden[:, config.prompt_length:]
