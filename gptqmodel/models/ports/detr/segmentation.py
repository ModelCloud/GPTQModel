# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DETR panoptic inference with query masks at one quarter resolution."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..runtime import ModelOutput
from .modeling import DetrForObjectDetection, DetrModel


class PanopticModel(DetrModel):
    def forward(self, pixels, pixel_mask):
        *levels, deepest = self.backbone.pyramid(pixels)
        projected = self.input_projection(deepest)
        return (*self.decode_features(projected, pixel_mask), projected, levels)


class BoxAttn(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attn_heads = heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)

    def forward(self, state, memory, mask):
        q = self.q(state).unflatten(-1, (self.attn_heads, -1))
        k = self.k(memory).unflatten(-1, (self.attn_heads, -1))
        scores = torch.einsum("bqhd,bshd->bqhs", q * q.shape[-1] ** -0.5, k)
        # Each query has one distribution over all heads and visible pixels.
        return (scores + mask).flatten(2).softmax(-1).view_as(scores)


class MaskHead(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        channels = [width + heads, width + heads, width // 2, width // 4, width // 8, width // 16]
        for index, (src, dst) in enumerate(zip(channels, channels[1:]), 1):
            self.add_module(f"lay{index}", nn.Conv2d(src, dst, 3, padding=1))
            self.add_module(f"gn{index}", nn.GroupNorm(8, dst))
        self.adapter1 = nn.Conv2d(1024, channels[2], 1)
        self.adapter2 = nn.Conv2d(512, channels[3], 1)
        self.adapter3 = nn.Conv2d(256, channels[4], 1)
        self.out_lay = nn.Conv2d(channels[-1], 1, 3, padding=1)

    def forward(self, features, weights, levels):
        sides = (self.adapter1(levels[2]), self.adapter2(levels[1]), self.adapter3(levels[0]))
        # Bound the expanded feature pyramid independently of the query count.
        result = []
        for group in weights.split(8, dim=1):
            size = group.shape[1]
            pixels = features[:, None].expand(-1, size, -1, -1, -1)
            x = torch.cat((pixels, group.unflatten(-1, features.shape[-2:])), dim=2).flatten(0, 1)
            x = self.gn1(self.lay1(x)).relu()
            x = self.gn2(self.lay2(x)).relu()
            for side, conv, norm in zip(sides, (self.lay3, self.lay4, self.lay5), (self.gn3, self.gn4, self.gn5)):
                x = F.interpolate(x, size=side.shape[-2:], mode="nearest")
                x = (x.unflatten(0, (-1, size)) + side[:, None]).flatten(0, 1)
                x = norm(conv(x)).relu()
            result.append(self.out_lay(x).view(features.shape[0], size, *x.shape[-2:]))
        return torch.cat(result, dim=1)


@dataclass
class PanopticOutput(ModelOutput):
    logits: torch.Tensor | None = None
    pred_boxes: torch.Tensor | None = None
    pred_masks: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    encoder_last_hidden_state: torch.Tensor | None = None


class DetrForSegmentation(DetrForObjectDetection):
    model_class = PanopticModel

    def build_heads(self, config):
        super().build_heads(config)
        width, heads = config.hidden_size, config.attn_heads
        if width % 128 or heads % 8:
            raise ValueError("DETR mask head requires width divisible by 128 and heads divisible by 8")
        self.bbox_attn = BoxAttn(width, heads)
        self.mask_head = MaskHead(width, heads)

    def predict(self, state, memory, mask, features, levels):
        masks = self.mask_head(features, self.bbox_attn(state, memory, mask), levels)
        return PanopticOutput(pred_masks=masks, **super().predict(state, memory))
