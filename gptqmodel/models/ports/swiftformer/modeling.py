# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import Objective

from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutput, ImageClassifierOutput, can_return_tuple
from .checkpoint import normalize_checkpoint_state
from .configuration import SwiftFormerConfig


def scale(config, width):
    return nn.Parameter(torch.full((width, 1, 1), config.layer_scale_init_value))


class LocalBlock(nn.Module):
    def __init__(self, config, width, ratio):
        super().__init__()
        self.depth_wise_conv = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.norm = nn.BatchNorm2d(width, eps=config.batch_norm_eps)
        self.point_wise_conv1 = nn.Conv2d(width, width * ratio, 1)
        self.point_wise_conv2 = nn.Conv2d(width * ratio, width, 1)
        self.layer_scale = scale(config, width)

    def forward(self, x):
        y = self.norm(self.depth_wise_conv(x))
        return x + self.layer_scale * self.point_wise_conv2(F.gelu(self.point_wise_conv1(y)))


class AdditiveAttn(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.w_g = nn.Parameter(torch.randn(width, 1))
        self.proj = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.scale = width**-0.5

    def forward(self, tokens):
        q = F.normalize(self.q(tokens), dim=-1)
        k = F.normalize(self.k(tokens), dim=-1)
        # The release normalizes one score per token on its singleton
        # feature axis. The global descriptor is the sum of normalized queries.
        weights = ((q @ self.w_g) * self.scale).softmax(-1)
        summary = (q * weights).sum(dim=1, keepdim=True)
        return self.out(q + self.proj(k * summary))


class SwiftStage(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        width = config.hidden_sizes[index]
        if index:
            self.downsample = nn.Sequential()
            self.downsample.add_module(
                "proj",
                nn.Conv2d(
                    config.hidden_sizes[index - 1],
                    width,
                    config.down_patch_size,
                    stride=config.down_stride,
                    padding=config.down_pad,
                ),
            )
            self.downsample.add_module("norm", nn.BatchNorm2d(width, eps=config.batch_norm_eps))
        else:
            self.downsample = nn.Identity()
        self.blocks = nn.Sequential(
            *(LocalBlock(config, width, config.mlp_ratio) for _ in range(config.depths[index] - 1))
        )
        self.local_representation = LocalBlock(config, width, 1)
        self.self_attn = AdditiveAttn(width)
        self.layer_scale_1 = scale(config, width)
        self.layer_scale_2 = scale(config, width)
        self.mlp = nn.Sequential()
        self.mlp.add_module("norm", nn.BatchNorm2d(width, eps=config.batch_norm_eps))
        self.mlp.add_module("up", nn.Conv2d(width, width * config.mlp_ratio, 1))
        self.mlp.add_module("act", nn.GELU())
        self.mlp.add_module("down", nn.Conv2d(width * config.mlp_ratio, width, 1))

    def forward(self, hidden_states, output_hidden_states=False, **kwargs):
        start = self.downsample(hidden_states)
        grid = self.local_representation(self.blocks(start))
        message = self.self_attn(grid.flatten(2).transpose(1, 2))
        grid = grid + self.layer_scale_1 * message.transpose(1, 2).reshape_as(grid)
        result = grid + self.layer_scale_2 * self.mlp(grid)
        return (result, start) if output_hidden_states else result


class SwiftFormerBase(TypedModelBase):
    config_class = SwiftFormerConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        width = config.hidden_sizes[0]
        self.embedder = nn.Sequential(
            nn.Conv2d(config.channels, width // 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(width // 2, eps=config.batch_norm_eps),
            nn.ReLU(),
            nn.Conv2d(width // 2, width, 3, stride=2, padding=1),
            nn.BatchNorm2d(width, eps=config.batch_norm_eps),
            nn.ReLU(),
        )
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(SwiftStage(config, i) for i in range(4))

    def get_input_embeddings(self):
        return self.embedder[0]

    def _features(self, pixel_values, output_hidden_states):
        grid = self.embedder(pixel_values.to(self.embedder[0].weight.dtype))
        states = []
        for layer in self.encoder.layers:
            if output_hidden_states:
                grid, start = layer(grid, output_hidden_states=True)
                states.extend((start, grid))
            else:
                grid = layer(grid)
        return grid, tuple(states) or None


class SwiftFormerModel(SwiftFormerBase):
    _keys_to_ignore_on_load_unexpected = [
        r"^(head|dist_head)\.(weight|bias)$",
        r"^norm\.(weight|bias|running_mean|running_var|num_batches_tracked)$",
    ]

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, **kwargs):
        grid, states = self._features(pixel_values, output_hidden_states)
        return BaseModelOutput(last_hidden_state=grid, hidden_states=states)


class SwiftFormerForImageClassification(SwiftFormerBase):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.norm = nn.BatchNorm2d(config.hidden_sizes[-1], eps=config.batch_norm_eps)
        self.head = nn.Linear(config.hidden_sizes[-1], config.num_labels)
        self.dist_head = nn.Linear(config.hidden_sizes[-1], config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, **kwargs):
        grid, states = self._features(pixel_values, output_hidden_states)
        pooled = self.norm(grid).flatten(2).mean(-1)
        return ImageClassifierOutput(
            logits=(self.head(pooled) + self.dist_head(pooled)) * 0.5, hidden_states=states
        )
