# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from ..convnext.modeling import ConvNextBlock, ConvNextEncoder, PatchStem
from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutputWithPooling, can_return_tuple
from ..runtime import initialization as init
from .checkpoint import normalize_checkpoint_state
from .configuration import DINOv3ConvNextConfig


class DINOv3ConvNextModel(TypedModelBase):
    config_class = DINOv3ConvNextConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = PatchStem(config)
        self.encoder = ConvNextEncoder(config)
        self.layernorm = nn.LayerNorm(config.hidden_sizes[-1], eps=config.layer_norm_eps)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, ConvNextBlock):
            init.constant_(module.layer_scale_parameter, self.config.layer_scale_init_value)

    def get_input_embeddings(self):
        return self.embeddings.patch_embeddings

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=None, **kwargs):
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        grid, states = self.encoder(self.embeddings(pixel_values), trace)
        # The DINOv3 stem belongs to stage zero. Its trace starts with the input image.
        if trace:
            states = (pixel_values, *states[1:])
        patches = grid.flatten(2).transpose(1, 2)
        pooled = patches.mean(dim=1, keepdim=True)
        features = self.layernorm(torch.cat((pooled, patches), dim=1))
        return BaseModelOutputWithPooling(last_hidden_state=features, pooler_output=features[:, 0], hidden_states=states)
