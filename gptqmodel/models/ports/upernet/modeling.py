# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import Objective

from ..convnext.modeling import ChannelNorm, ConvNextBlock, ConvNextEncoder, PatchStem
from ..model_entry import TypedModelBase
from ..runtime import can_return_tuple
from ..runtime import initialization as init
from ..segformer.modeling import SegformerOutput
from .checkpoint import normalize_checkpoint_state
from .configuration import UperNetConfig


class FeatureBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = PatchStem(config)
        self.encoder = ConvNextEncoder(config)
        self.hidden_states_norms = nn.ModuleDict(
            {f"stage{index}": ChannelNorm(width, eps=1e-6) for index, width in enumerate(config.hidden_sizes, 1)}
        )

    def forward(self, pixels):
        _, states = self.encoder(self.embeddings(pixels), True)
        features = [norm(state) for norm, state in zip(self.hidden_states_norms.values(), states[1:], strict=True)]
        return features, states


class FeatureConv(nn.Module):
    def __init__(self, inputs, outputs, kernel=3):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False)
        self.batch_norm = nn.BatchNorm2d(outputs)

    def forward(self, grid):
        return F.relu(self.batch_norm(self.conv(grid)))


def resize(grid, target):
    return F.interpolate(grid, size=target.shape[-2:], mode="bilinear", align_corners=False)


class PyramidHead(nn.Module):
    def __init__(self, config, widths):
        super().__init__()
        dim = config.hidden_size
        self.psp_modules = nn.ModuleList(
            nn.Sequential(nn.AdaptiveAvgPool2d(scale), FeatureConv(widths[-1], dim, 1)) for scale in config.pool_scales
        )
        self.bottleneck = FeatureConv(widths[-1] + len(config.pool_scales) * dim, dim)
        self.lateral_convs = nn.ModuleList(FeatureConv(width, dim, 1) for width in widths[:-1])
        self.fpn_convs = nn.ModuleList(FeatureConv(dim, dim) for _ in widths[:-1])
        self.fpn_bottleneck = FeatureConv(len(widths) * dim, dim)
        self.classifier = nn.Conv2d(dim, config.num_labels, 1)

    def forward(self, features):
        deepest = features[-1]
        pooled = [resize(branch(deepest), deepest) for branch in self.psp_modules]
        coarse = self.bottleneck(torch.cat([deepest, *pooled], dim=1))
        # Merge coarse context into each finer lateral before spatial refinement.
        levels = [coarse]
        for lateral, grid in zip(reversed(self.lateral_convs), reversed(features[:-1]), strict=True):
            levels.append(lateral(grid) + resize(levels[-1], grid))
        maps = [conv(grid) for conv, grid in zip(self.fpn_convs, reversed(levels[1:]), strict=True)]
        aligned = [maps[0], *(resize(grid, maps[0]) for grid in [*maps[1:], coarse])]
        return self.classifier(self.fpn_bottleneck(torch.cat(aligned, dim=1)))


class AuxiliaryHead(nn.Module):
    """Retain the released training branch during inference and packed export."""

    def __init__(self, config, inputs):
        super().__init__()
        self.convs = nn.ModuleList([FeatureConv(inputs, config.auxiliary_channels)])
        self.classifier = nn.Conv2d(config.auxiliary_channels, config.num_labels, 1)


class UperNetForSemanticSegmentation(TypedModelBase):
    objective = Objective.SEMANTIC_SEGMENTATION
    config_class = UperNetConfig
    base_model_prefix = "backbone"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.backbone = FeatureBackbone(config.backbone_config)
        self.decode_head = PyramidHead(config, config.backbone_config.hidden_sizes)
        self.auxiliary_head = AuxiliaryHead(config, config.auxiliary_in_channels) if config.use_auxiliary_head else None
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, ConvNextBlock):
            init.constant_(module.layer_scale_parameter, self.config.backbone_config.layer_scale_init_value)

    def get_input_embeddings(self):
        return self.backbone.embeddings.patch_embeddings

    @can_return_tuple
    def forward(self, pixel_values, labels=None, output_hidden_states=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("UperNet supports inference only")
        if pixel_values.ndim != 4 or not pixel_values.numel() or min(pixel_values.shape[-2:]) < 32:
            raise ValueError("UperNet requires a nonempty BCHW batch with at least 32 pixels per axis")
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        features, states = self.backbone(pixel_values)
        logits = resize(self.decode_head(features), pixel_values)
        return SegformerOutput(logits=logits, hidden_states=states if trace else None)
