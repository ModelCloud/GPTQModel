# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from ..donut.modeling import DonutVisionMLP
from ..model_entry import TypedModelBase
from ..runtime import ImageClassifierOutput, can_return_tuple
from ..runtime import initialization as init
from .checkpoint import normalize_checkpoint_state
from .configuration import ConvNextConfig


class ChannelNorm(nn.LayerNorm):
    def forward(self, grid):
        return super().forward(grid.movedim(1, -1)).movedim(-1, 1)


class PatchStem(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_sizes[0]
        self.patch_embeddings = nn.Conv2d(config.channels, width, config.patch_size, stride=config.patch_size)
        self.layernorm = ChannelNorm(width, eps=1e-6)

    def forward(self, pixels):
        return self.layernorm(self.patch_embeddings(pixels.to(self.patch_embeddings.weight.dtype)))


class ConvNextBlock(nn.Module):
    def __init__(self, config, width, previous=None):
        super().__init__()
        self.downsampling_layer = nn.Identity() if previous is None else nn.Sequential(
            ChannelNorm(previous, eps=1e-6), nn.Conv2d(previous, width, 2, stride=2),
        )
        self.dwconv = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.layernorm = nn.LayerNorm(width, eps=1e-6)
        self.mlp = DonutVisionMLP(config, width)
        self.layer_scale_parameter = nn.Parameter(torch.empty(width))

    def forward(self, hidden_states, **kwargs):
        residual = self.downsampling_layer(hidden_states)
        spatial = self.dwconv(residual)
        tokens = spatial.flatten(2).transpose(1, 2)
        mixed = self.mlp(self.layernorm(tokens))
        return residual + (mixed * self.layer_scale_parameter).transpose(1, 2).reshape_as(spatial)


class ConvNextEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList()
        self.stage_ends = set()
        previous = None
        for width, depth in zip(config.hidden_sizes, config.depths):
            self.layers.append(ConvNextBlock(config, width, previous))
            self.layers.extend(ConvNextBlock(config, width) for _ in range(depth - 1))
            self.stage_ends.add(len(self.layers))
            previous = width

    def forward(self, grid, output_hidden_states):
        states = [grid] if output_hidden_states else []
        for index, layer in enumerate(self.layers, 1):
            grid = layer(grid)
            if output_hidden_states and index in self.stage_ends:
                states.append(grid)
        return grid, tuple(states) or None


class ConvNextForImageClassification(TypedModelBase):
    config_class = ConvNextConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = PatchStem(config)
        self.encoder = ConvNextEncoder(config)
        self.layernorm = nn.LayerNorm(config.hidden_sizes[-1], eps=config.layer_norm_eps)
        self.classifier = nn.Linear(config.hidden_sizes[-1], config.num_labels)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, ConvNextBlock):
            init.constant_(module.layer_scale_parameter, self.config.layer_scale_init_value)

    def get_input_embeddings(self):
        return self.embeddings.patch_embeddings

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("ConvNeXt supports classifier inference only")
        grid, states = self.encoder(self.embeddings(pixel_values), output_hidden_states)
        pooled = self.layernorm(grid.mean(dim=(-2, -1)))
        return ImageClassifierOutput(logits=self.classifier(pooled), hidden_states=states)
