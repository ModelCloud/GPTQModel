# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RF-DETR dense per-query instance masks."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..d_fine.encoder import DFineFeedForward
from ..d_fine.modeling import DFineDetectionOutput
from .modeling import RfDetrForObjectDetection


@dataclass
class RfDetrSegmentationOutput(DFineDetectionOutput):
    pred_masks: torch.Tensor | None = None


class SpatialBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.dwconv = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.input_layernorm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, width)

    def forward(self, features):
        state = self.input_layernorm(self.dwconv(features).movedim(1, -1))
        return features + F.gelu(self.pwconv1(state)).movedim(-1, 1)


class MaskHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        if (
            not 0 < config.mask_downsample_ratio <= config.backbone_config.image_size
            or config.segmentation_head_activation_function != "gelu"
        ):
            raise ValueError("RF-DETR masks require a positive stride and GELU")
        self.size = config.backbone_config.image_size // config.mask_downsample_ratio
        self.blocks = nn.Sequential(*(SpatialBlock(width) for _ in range(config.decoder_layers)))
        self.spatial_features_proj = nn.Conv2d(width, width, 1)
        self.query_layernorm = nn.LayerNorm(width)
        self.mlp = DFineFeedForward(width, 4 * width, "gelu")
        self.query_features_proj = nn.Linear(width, width)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, features, queries):
        grid = F.interpolate(features, size=(self.size, self.size), mode="bilinear", align_corners=False)
        pixels = self.spatial_features_proj(self.blocks(grid))
        weights = self.query_features_proj(queries + self.mlp(self.query_layernorm(queries)))
        scores = weights @ pixels.flatten(2)
        return scores.unflatten(-1, (self.size, self.size)) + self.bias


class RfDetrForInstanceSegmentation(RfDetrForObjectDetection):
    def __init__(self, config):
        super().__init__(config)
        self.segmentation_head = MaskHead(config)
        self.post_init()

    def _prediction(self, x, boxes, features):
        detection = super()._prediction(x, boxes, features)
        return RfDetrSegmentationOutput(**detection, pred_masks=self.segmentation_head(features, x))
