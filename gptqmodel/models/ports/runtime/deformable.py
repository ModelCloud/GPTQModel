# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared multiscale point sampling for vision detectors."""

import torch
from torch import nn

from .vision import deformable_bilinear_sample


def feature_centers(shape, like):
    height, width = shape
    row, col = torch.meshgrid(
        torch.arange(height, dtype=like.dtype, device=like.device),
        torch.arange(width, dtype=like.dtype, device=like.device),
        indexing="ij",
    )
    return torch.stack((col, row), dim=-1).flatten(0, 1) + 0.5


def valid_sizes(mask):
    return torch.stack((mask[:, 0].sum(1), mask[:, :, 0].sum(1)), dim=-1)


class DeformableAttn(nn.Module):
    def __init__(self, config, heads, points):
        super().__init__()
        width = config.hidden_size
        self.attn_heads = heads
        self.head_dim = width // heads
        self.levels = config.feature_levels
        self.points = points
        self.sample_counts = (points,) * self.levels
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.offset_projection = nn.Linear(width, heads * self.levels * points * 2)
        self.weight_projection = nn.Linear(width, heads * self.levels * points)

    def forward(self, queries, memory, visible, anchors, shapes):
        values = self.v(memory).masked_fill(~visible[..., None], 0).unflatten(-1, (self.attn_heads, self.head_dim))
        offsets = self.offset_projection(queries).unflatten(-1, (self.attn_heads, self.levels, self.points, 2))
        weights = self.weight_projection(queries).unflatten(-1, (self.attn_heads, self.levels * self.points))
        weights = weights.softmax(-1)
        if anchors.size(-1) == 4:
            grids = anchors[:, :, None, :, None, :2] + (
                offsets / self.points * anchors[:, :, None, :, None, 2:] * 0.5
            )
        else:
            scale = offsets.new_tensor([(width, height) for height, width in shapes])
            grids = anchors[:, :, None, :, None] + offsets / scale[None, None, None, :, None]
        sampled = deformable_bilinear_sample(values, shapes, grids.flatten(3, 4), weights, self.sample_counts)
        return self.out(sampled)
