# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel_torch.execution_traits import Objective
from gptqmodel_torch.feature_norm import global_response_norm

from ..backbone import BackboneOutput
from ..donut.modeling import DonutVisionMLP
from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutputWithPooling, ImageClassifierOutput, can_return_tuple
from ..runtime import initialization as init
from .checkpoint import normalize_checkpoint_state
from .configuration import ConvNextConfig, ConvNextV2Config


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


class ConvNextBaseBlock(nn.Module):
    def __init__(self, config, width, previous=None):
        super().__init__()
        self.downsampling_layer = nn.Identity() if previous is None else nn.Sequential(
            ChannelNorm(previous, eps=1e-6), nn.Conv2d(previous, width, 2, stride=2),
        )
        self.dwconv = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.layernorm = nn.LayerNorm(width, eps=1e-6)
        self.mlp = DonutVisionMLP(config, width)

    def forward(self, hidden_states, **kwargs):
        residual = self.downsampling_layer(hidden_states)
        spatial = self.dwconv(residual)
        tokens = spatial.flatten(2).transpose(1, 2)
        mixed = self.mix_channels(self.layernorm(tokens))
        return residual + mixed.transpose(1, 2).reshape_as(spatial)


class ConvNextBlock(ConvNextBaseBlock):
    def __init__(self, config, width, previous=None):
        super().__init__(config, width, previous)
        self.layer_scale_parameter = nn.Parameter(torch.empty(width))

    def mix_channels(self, tokens):
        return self.mlp(tokens) * self.layer_scale_parameter


class GlobalResponseNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(1, 1, 1, width))
        self.bias = nn.Parameter(torch.empty_like(self.weight))

    def forward(self, tokens):
        # Each channel competes with the mean response of the same image.
        return global_response_norm(tokens, self.weight, self.bias)


class ConvNextV2Block(ConvNextBaseBlock):
    def __init__(self, config, width, previous=None):
        super().__init__(config, width, previous)
        self.grn = GlobalResponseNorm(self.mlp.up.out_features)

    def mix_channels(self, tokens):
        expanded = self.mlp.activation(self.mlp.up(tokens))
        return self.mlp.down(self.grn(expanded))


class ConvNextEncoder(nn.Module):
    def __init__(self, config, block_class=ConvNextBlock):
        super().__init__()
        self.layers = nn.ModuleList()
        self.stage_ends = set()
        previous = None
        for width, depth in zip(config.hidden_sizes, config.depths):
            self.layers.append(block_class(config, width, previous))
            self.layers.extend(block_class(config, width) for _ in range(depth - 1))
            self.stage_ends.add(len(self.layers))
            previous = width

    def forward(self, grid, output_hidden_states):
        states = [grid] if output_hidden_states else []
        for index, layer in enumerate(self.layers, 1):
            grid = layer(grid)
            if output_hidden_states and index in self.stage_ends:
                states.append(grid)
        return grid, tuple(states) or None


class ConvNextBase(TypedModelBase):
    config_class = ConvNextConfig
    block_class = ConvNextBlock
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = PatchStem(config)
        self.encoder = ConvNextEncoder(config, self.block_class)
        self._build_output(config)

    def _build_output(self, config):
        self.layernorm = nn.LayerNorm(config.hidden_sizes[-1], eps=config.layer_norm_eps)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, ConvNextBlock):
            init.constant_(module.layer_scale_parameter, self.config.layer_scale_init_value)
        elif isinstance(module, GlobalResponseNorm):
            init.zeros_(module.weight)
            init.zeros_(module.bias)

    def get_input_embeddings(self):
        return self.embeddings.patch_embeddings

    def _features(self, pixel_values, output_hidden_states):
        grid, states = self.encoder(self.embeddings(pixel_values), output_hidden_states)
        return grid, self.layernorm(grid.mean(dim=(-2, -1))), states


class ConvNextModel(ConvNextBase):
    _keys_to_ignore_on_load_unexpected = [r"^classifier\.(weight|bias)$"]

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, **kwargs):
        grid, pooled, states = self._features(pixel_values, output_hidden_states)
        return BaseModelOutputWithPooling(
            last_hidden_state=grid,
            pooler_output=pooled,
            hidden_states=states,
        )


class ConvNextV2Model(ConvNextModel):
    config_class = ConvNextV2Config
    block_class = ConvNextV2Block


class ConvNextForImageClassification(ConvNextBase):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(config.hidden_sizes[-1], config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("ConvNeXt supports classifier inference only")
        _, pooled, states = self._features(pixel_values, output_hidden_states)
        return ImageClassifierOutput(logits=self.classifier(pooled), hidden_states=states)


class ConvNextV2ForImageClassification(ConvNextForImageClassification):
    objective = Objective.IMAGE_CLASSIFICATION
    config_class = ConvNextV2Config
    block_class = ConvNextV2Block


class ConvNextBackbone(ConvNextBase):
    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    def _build_output(self, config):
        widths = [config.hidden_sizes[0], *config.hidden_sizes]
        self.channels = [widths[i] for i in config.out_indices]
        self.hidden_states_norms = nn.ModuleDict({
            name: ChannelNorm(width, eps=1e-6)
            for name, width in zip(config.out_features, self.channels)
        })

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, **kwargs):
        _, states = self.encoder(self.embeddings(pixel_values), output_hidden_states=True)
        maps = tuple(norm(states[i]) for norm, i in zip(self.hidden_states_norms.values(), self.config.out_indices))
        return BackboneOutput(feature_maps=maps, hidden_states=states if output_hidden_states else None)


class ConvNextV2Backbone(ConvNextBackbone):
    config_class = ConvNextV2Config
    block_class = ConvNextV2Block
