# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Sample encoder feature maps and refine D-FINE query boxes."""

import torch
from torch import nn
from torch.nn import functional as F

from ..runtime.vision import deformable_bilinear_sample
from .encoder import DFineFeedForward, DFineSelfAttn


class RegressionHead(nn.Module):
    activation = staticmethod(torch.relu)

    def __init__(self, inputs, width, outputs, depth):
        super().__init__()
        widths = (inputs, *((width,) * (depth - 1)), outputs)
        self.layers = nn.ModuleList(nn.Linear(before, after) for before, after in zip(widths[:-1], widths[1:]))

    def forward(self, state):
        for layer in self.layers[:-1]:
            state = self.activation(layer(state))
        return self.layers[-1](state)


class DFineCrossAttn(nn.Module):
    def __init__(self, config, *, fixed_points=None):
        super().__init__()
        self.attn_heads = config.decoder_attention_heads
        self.sample_counts = config.decoder_points
        self.offset_scale = config.decoder_offset_scale
        total_points = self.attn_heads * sum(self.sample_counts)
        self.sampling_offsets = nn.Linear(config.hidden_size, 2 * total_points)
        self.sampling_weights = nn.Linear(config.hidden_size, total_points)
        self.fixed_points = fixed_points
        if fixed_points is None:
            self.num_points_scale = nn.Buffer(torch.tensor(
                [1.0 / count for count in self.sample_counts for _ in range(count)], dtype=torch.float32,
            ))

    def forward(self, state, memory, boxes, spatial_shapes):
        offsets = self.sampling_offsets(state).unflatten(-1, (self.attn_heads, -1, 2))
        weights = self.sampling_weights(state).unflatten(-1, (self.attn_heads, -1)).softmax(-1)
        if self.fixed_points is None:
            offsets = offsets * self.num_points_scale.to(state)[None, None, None, :, None]
        else:
            offsets = offsets / self.fixed_points
        region = boxes[..., None, None, 2:] * self.offset_scale
        positions = boxes[..., None, None, :2] + offsets * region
        return deformable_bilinear_sample(
            memory.unflatten(-1, (self.attn_heads, -1)), spatial_shapes, positions, weights, self.sample_counts,
        )


class DFineResidualGate(nn.Module):
    def __init__(self, width, epsilon, norm_class=nn.LayerNorm):
        super().__init__()
        self.gate = nn.Linear(2 * width, 2 * width)
        self.norm = norm_class(width, eps=epsilon)

    def forward(self, state, update):
        gates = self.gate(torch.cat((state, update), dim=-1)).sigmoid()
        retained, added = gates.chunk(2, dim=-1)
        return self.norm(retained * state + added * update)


class DFineDecoderLayer(nn.Module):
    norm_class = nn.LayerNorm
    norm_eps = None

    @staticmethod
    def make_mlp(config):
        return DFineFeedForward(config.hidden_size, config.decoder_ffn_dim, config.decoder_activation_function)

    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.self_attn = DFineSelfAttn(config, width, config.decoder_attention_heads, config.attention_dropout)
        epsilon = self.norm_eps or config.layer_norm_eps
        self.input_layernorm = self.norm_class(width, eps=epsilon)
        self.cross_attn = DFineCrossAttn(config)
        self.gateway = DFineResidualGate(width, epsilon, self.norm_class)
        self.mlp = self.make_mlp(config)
        self.pre_mlp_layernorm = self.norm_class(width, eps=epsilon)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, state, positions, boxes, memory, spatial_shapes):
        state = self.input_layernorm(state + self.dropout(self.self_attn(state, positions)))
        update = self.cross_attn(state + positions, memory, boxes, spatial_shapes)
        state = self.gateway(state, self.dropout(update))
        return self.pre_mlp_layernorm((state + self.mlp(state)).clamp(-65504, 65504))


class DFineQualityHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_prob_values = config.top_prob_values
        self.reg_conf = RegressionHead(4 * (config.top_prob_values + 1), config.lqe_hidden_dim, 1, config.lqe_layers)

    def forward(self, edge_probabilities):
        highest = edge_probabilities.topk(self.top_prob_values, dim=-1).values
        summary = torch.cat((highest, highest.mean(dim=-1, keepdim=True)), dim=-1)
        return self.reg_conf(summary.flatten(-2))


def bin_offsets(max_bin, upper, scale):
    bound = (upper * scale).abs()
    powers = (bound + 1).pow(2 / (max_bin - 2)) ** torch.arange(1, max_bin // 2, device=bound.device)
    positive = powers - 1
    return torch.cat((-2 * bound, -positive.flip(0), torch.zeros_like(bound), positive, 2 * bound))


def refine_edges(anchor, distances, scale):
    half = anchor[..., 2:] * 0.5
    delta = anchor[..., 2:] / scale.abs()
    lower = anchor[..., :2] - (half + distances[..., :2] * delta)
    upper = anchor[..., :2] + half + distances[..., 2:] * delta
    return torch.cat(((lower + upper) * 0.5, upper - lower), dim=-1)


class DFineDecoder(nn.Module):
    layer_class = DFineDecoderLayer

    @staticmethod
    def make_position_head(width):
        return RegressionHead(4, 2 * width, width, 2)

    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.eval_layer = config.inference_layer
        self.bins = config.max_num_bins + 1
        self.layers = nn.ModuleList(self.layer_class(config) for _ in range(config.decoder_layers))
        self.query_pos_head = self.make_position_head(width)
        self.pre_bbox_head = RegressionHead(width, width, 4, 3)
        self.bbox_embed = nn.ModuleList(
            RegressionHead(width, width, 4 * self.bins, 3) for _ in self.layers
        )
        self.class_embed = nn.ModuleList(nn.Linear(width, config.num_labels) for _ in self.layers)
        self.lqe_layers = nn.ModuleList(DFineQualityHead(config) for _ in self.layers)
        self.up = nn.Parameter(torch.tensor([config.up]), requires_grad=False)
        self.reg_scale = nn.Parameter(torch.tensor([config.reg_scale]), requires_grad=False)

    def forward(self, state, boxes, memory, spatial_shapes):
        previous = 0
        corrections = 0
        bins = bin_offsets(self.bins - 1, self.up, self.reg_scale).to(state)
        for index, layer in enumerate(self.layers):
            positions = self.query_pos_head(boxes).clamp(-10, 10)
            state = layer(state, positions, boxes, memory, spatial_shapes)
            if index == 0:
                numer = boxes.clamp(min=1e-5)
                denom = (1 - boxes).clamp(min=1e-5)
                anchor = (self.pre_bbox_head(state) + (numer / denom).log()).sigmoid()
            corrections = corrections + self.bbox_embed[index](state + previous)
            probabilities = corrections.unflatten(-1, (4, self.bins)).softmax(-1)
            offsets = F.linear(probabilities, bins)
            boxes = refine_edges(anchor, offsets, self.reg_scale)
            if index == self.eval_layer:
                logits = self.class_embed[index](state) + self.lqe_layers[index](probabilities)
                return state, logits, boxes
            previous = state
        raise RuntimeError("D-FINE inference layer is outside the decoder")
