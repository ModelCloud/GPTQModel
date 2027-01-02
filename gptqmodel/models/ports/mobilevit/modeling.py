# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MobileViT features, classification and segmentation using a native ViT encoder for each patch grid."""

from copy import copy

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import Objective

from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutputWithPooling, ImageClassifierOutput, can_return_tuple
from ..segformer.modeling import SegformerOutput
from ..vit.modeling import ViTEncoder
from .checkpoint import normalize_checkpoint_state
from .configuration import MobileViTConfig


def _conv(src, dst, kernel=1, stride=1, *, groups=1, activate=True):
    layers = [
        nn.Conv2d(src, dst, kernel, stride, padding=kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(dst),
    ]
    if activate:
        layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class InvertedResidual(nn.Module):
    def __init__(self, config, src, dst, stride):
        super().__init__()
        width = int(src * config.expand_ratio)
        self.expand_1x1 = _conv(src, width)
        self.conv_3x3 = _conv(width, width, 3, stride, groups=width)
        self.reduce_1x1 = _conv(width, dst, activate=False)
        self.skip = stride == 1 and src == dst

    def forward(self, x):
        y = self.reduce_1x1(self.conv_3x3(self.expand_1x1(x)))
        return x + y if self.skip else y


class PatchStage(nn.Module):
    def __init__(self, config, index, depth):
        super().__init__()
        src, dst = config.neck_hidden_sizes[index + 2:index + 4]
        width = config.hidden_sizes[index]
        self.patch = config.patch_size
        stride = 1 if index == 2 and config.output_stride == 16 else 2
        self.downsampling_layer = InvertedResidual(config, src, dst, stride)
        self.conv_kxk = _conv(dst, dst, 3)
        self.conv_1x1 = nn.Sequential(nn.Conv2d(dst, width, 1, bias=False))
        local = copy(config)
        local.hidden_size = width
        local.intermediate_size = int(width * config.mlp_ratio)
        local.layers_hidden = depth
        self.encoder = ViTEncoder(local)
        self.layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.conv_projection = _conv(width, dst)
        self.fusion = _conv(2 * dst, dst, 3)

    def forward(self, x):
        residual = self.downsampling_layer(x)
        local = self.conv_1x1(self.conv_kxk(residual))
        batch, width, height, width_px = local.shape
        p = self.patch
        rows, cols = (height + p - 1) // p, (width_px + p - 1) // p
        resize = height % p or width_px % p
        if resize:
            local = F.interpolate(local, (rows * p, cols * p), mode="bilinear", align_corners=False)
        # Each offset inside a patch attends to the same offset in all other patches.
        patches = local.reshape(batch, width, rows, p, cols, p).permute(0, 3, 5, 2, 4, 1)
        tokens = patches.reshape(batch * p * p, rows * cols, width)
        mixed = self.layernorm(self.encoder(tokens).last_hidden_state)
        grid = mixed.reshape(batch, p, p, rows, cols, width).permute(0, 5, 3, 1, 4, 2)
        grid = grid.reshape(batch, width, rows * p, cols * p)
        if resize:
            grid = F.interpolate(grid, (height, width_px), mode="bilinear", align_corners=False)
        return self.fusion(torch.cat((residual, self.conv_projection(grid)), dim=1))


class MobileViTBase(TypedModelBase):
    config_class = MobileViTConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        channels = config.neck_hidden_sizes
        self.conv_stem = _conv(config.channels, channels[0], 3, 2)
        self.stages = nn.ModuleList([
            nn.Sequential(InvertedResidual(config, channels[0], channels[1], 1)),
            nn.Sequential(
                InvertedResidual(config, channels[1], channels[2], 2),
                InvertedResidual(config, channels[2], channels[2], 1),
                InvertedResidual(config, channels[2], channels[2], 1),
            ),
            *(PatchStage(config, i, depth) for i, depth in enumerate((2, 4, 3))),
        ])


    def get_input_embeddings(self):
        return self.conv_stem[0]

    def _features(self, pixel_values, output_hidden_states, labels):
        if labels is not None:
            raise NotImplementedError("MobileViT supports inference only")
        x = self.conv_stem(pixel_values.to(dtype=self.conv_stem[0].weight.dtype))
        states = []
        for stage in self.stages:
            x = stage(x)
            if output_hidden_states:
                states.append(x)
        return x, tuple(states) or None


class ExpandedMobileViT(MobileViTBase):
    def __init__(self, config):
        super().__init__(config)
        channels = config.neck_hidden_sizes
        self.conv_1x1_exp = _conv(channels[-2], channels[-1])

    def _expanded_features(self, pixel_values, output_hidden_states, labels):
        x, states = self._features(pixel_values, output_hidden_states, labels)
        grid = self.conv_1x1_exp(x)
        return grid, grid.mean(dim=(-2, -1)), states


class MobileViTModel(ExpandedMobileViT):
    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        grid, pooled, states = self._expanded_features(pixel_values, output_hidden_states, labels)
        return BaseModelOutputWithPooling(last_hidden_state=grid, pooler_output=pooled, hidden_states=states)


class MobileViTForImageClassification(ExpandedMobileViT):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(config.neck_hidden_sizes[-1], config.num_labels)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        _, pooled, states = self._expanded_features(pixel_values, output_hidden_states, labels)
        return ImageClassifierOutput(logits=self.classifier(pooled), hidden_states=states)


def _branch(src, dst, rate=0):
    return nn.Sequential(
        nn.Conv2d(src, dst, 3 if rate else 1, padding=rate, dilation=rate or 1, bias=False),
        nn.BatchNorm2d(dst),
        nn.ReLU(),
    )


class GlobalContext(nn.Module):
    def __init__(self, src, dst):
        super().__init__()
        self.conv_1x1 = _branch(src, dst)

    def forward(self, x):
        context = self.conv_1x1(x.mean(dim=(-2, -1), keepdim=True))
        return context.expand(-1, -1, *x.shape[-2:])


class AtrousPyramid(nn.Module):
    def __init__(self, config):
        super().__init__()
        src, dst = config.neck_hidden_sizes[-2], config.aspp_out_channels
        self.convs = nn.ModuleList([
            _branch(src, dst), *(_branch(src, dst, rate) for rate in config.atrous_rates), GlobalContext(src, dst),
        ])
        self.project = _branch(len(self.convs) * dst, dst)
        self.dropout = nn.Dropout(config.aspp_dropout_prob)

    def forward(self, x):
        return self.dropout(self.project(torch.cat([branch(x) for branch in self.convs], dim=1)))


class DeepLabHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.aspp = AtrousPyramid(config)
        self.dropout = nn.Dropout2d(config.classifier_dropout_prob)
        self.classifier = nn.Sequential(nn.Conv2d(config.aspp_out_channels, config.num_labels, 1))

    def forward(self, x):
        return self.classifier(self.dropout(self.aspp(x)))


class MobileViTForSemanticSegmentation(MobileViTBase):
    objective = Objective.SEMANTIC_SEGMENTATION
    def __init__(self, config):
        super().__init__(config)
        self.segmentation_head = DeepLabHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        x, states = self._features(pixel_values, output_hidden_states, labels)
        return SegformerOutput(logits=self.segmentation_head(x), hidden_states=states)
