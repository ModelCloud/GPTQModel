# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from ..backbone import BackboneOutput
from ..convnext.modeling import ConvNextBase
from ..runtime import BaseModelOutputWithPooling, can_return_tuple
from .checkpoint import normalize_checkpoint_state
from .configuration import DINOv3ConvNextConfig


class DINOv3ConvNextBase(ConvNextBase):
    config_class = DINOv3ConvNextConfig
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    def _encode(self, pixel_values, trace):
        grid, states = self.encoder(self.embeddings(pixel_values), trace)
        # The DINOv3 stem belongs to stage zero. Its trace starts with the input image.
        return grid, (pixel_values, *states[1:]) if trace else None


class DINOv3ConvNextBackbone(DINOv3ConvNextBase):
    def _build_output(self, config):
        widths = (config.num_channels, *config.hidden_sizes)
        self.channels = [widths[i] for i in config.out_indices]

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=None, **kwargs):
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        _, states = self._encode(pixel_values, True)
        maps = tuple(states[i] for i in self.config.out_indices)
        return BackboneOutput(feature_maps=maps, hidden_states=states if trace else None)


class DINOv3ConvNextModel(DINOv3ConvNextBase):
    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=None, **kwargs):
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        grid, states = self._encode(pixel_values, trace)
        patches = grid.flatten(2).transpose(1, 2)
        pooled = patches.mean(dim=1, keepdim=True)
        features = self.layernorm(torch.cat((pooled, patches), dim=1))
        return BaseModelOutputWithPooling(last_hidden_state=features, pooler_output=features[:, 0], hidden_states=states)
