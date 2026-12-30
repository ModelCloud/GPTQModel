# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared Pixtral axial rotations, feed-forward layers and spatial patch merger."""

import torch
from torch import nn

from .activations import ACT2FN
from .llama_layers import GatedMLP, LlamaRMSNorm


class PixtralVisionRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.head_dim
        self.theta = config.rope_parameters["rope_theta"]
        freq = self.frequencies()
        self.register_buffer("inv_freq", freq, persistent=False)
        self.register_buffer("original_inv_freq", freq.clone(), persistent=False)

    def frequencies(self):
        bins = torch.arange(0, self.head_dim, 2, dtype=torch.float32)
        frequencies = 1 / (self.theta ** (bins / self.head_dim))
        return torch.cat((frequencies[::2], frequencies[1::2]))

    def forward(self, x, position_ids):
        row_freq, col_freq = self.inv_freq.chunk(2)
        rows, cols = position_ids.unbind(-1)
        phase = torch.cat((rows[:, None] * row_freq, cols[:, None] * col_freq), dim=-1).repeat(1, 2)
        return phase.cos().to(x.dtype), phase.sin().to(x.dtype)


class PixtralMLP(GatedMLP):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size, bias=False, linear=nn.Linear)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return super().forward(x, self.act_fn)


class Mistral3PatchMerger(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.vision_config.patch_size
        width = config.vision_config.hidden_size
        self.merging_layer = nn.Linear(width * self.spatial_merge_size**2, width, bias=False)

    def forward(self, image_features, image_sizes):
        grids = (torch.as_tensor(image_sizes) // self.patch_size).tolist()
        blocks = []
        offset = 0
        for height, width in grids:
            end = offset + height * width
            image = image_features[offset:end].T.reshape(1, -1, height, width)
            tiles = nn.functional.unfold(image, self.spatial_merge_size, stride=self.spatial_merge_size)
            blocks.append(tiles.squeeze(0).T)
            offset = end
        return self.merging_layer(torch.cat(blocks))


class Mistral3MultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        vision_width = config.vision_config.hidden_size
        text_width = config.text_config.hidden_size
        layers = config.vision_feature_layer
        count = len(layers) if isinstance(layers, list) else 1
        self.norm = LlamaRMSNorm(vision_width, config.text_config.rms_norm_eps)
        self.patch_merger = Mistral3PatchMerger(config)
        self.linear_1 = nn.Linear(count * vision_width, text_width, bias=config.multimodal_projector_bias)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(text_width, text_width, bias=config.multimodal_projector_bias)

    def forward(self, image_features, image_sizes):
        merged = self.patch_merger(self.norm(image_features), image_sizes)
        return self.linear_2(self.act(self.linear_1(merged)))
