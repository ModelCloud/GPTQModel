# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Read line crops through an HGNetV2 backbone and the shared PP-OCRv5 SVTR head."""

import torch
from torch import nn
from torch.nn import functional as F

from ..pp_ocrv5_mobile_rec.modeling import ConvNorm, PPOCRV5MobileRecForTextRecognition, ScalarAffine
from .configuration import PPOCRV5ServerRecConfig


class HGNetConv(ConvNorm):
    def __init__(self, inputs, outputs, kernel, *, stride=1, groups=1, activation="relu", affine=False):
        super().__init__(inputs, outputs, kernel, stride=stride, groups=groups, activation=activation,
                         padding=(kernel - 1) // 2)
        if activation is not None and affine:
            self.affine = ScalarAffine()


class HGNetStem(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_channels, middle, output = config.stem_channels
        geometry = (
            (self.input_channels, middle, 3), (middle, middle // 2, 2), (middle // 2, middle, 2),
            (2 * middle, middle, 3), (middle, output, 1),
        )
        self.layers = nn.ModuleList(
            HGNetConv(inputs, outputs, kernel, stride=stride, activation=config.hidden_act,
                      affine=config.use_learnable_affine_block)
            for (inputs, outputs, kernel), stride in zip(geometry, config.stem_strides, strict=True)
        )

    def forward(self, pixels):
        if pixels.shape[1] != self.input_channels:
            raise ValueError("The HGNetV2 input channel count must match its stem")
        embedded = F.pad(self.layers[0](pixels.to(dtype=self.layers[0].conv.weight.dtype)), (0, 1, 0, 1))
        reduced = F.pad(self.layers[1](embedded), (0, 1, 0, 1))
        branches = torch.cat((F.max_pool2d(embedded, 2, stride=1, ceil_mode=True), self.layers[2](reduced)), dim=1)
        return self.layers[4](self.layers[3](branches))


class HGNetLightConv(nn.Sequential):
    def __init__(self, inputs, outputs, kernel, affine):
        super().__init__()
        self.pointwise = HGNetConv(inputs, outputs, 1, activation=None)
        self.depthwise = HGNetConv(outputs, outputs, kernel, groups=outputs, affine=affine)


class HGNetAggregationBlock(nn.Module):
    def __init__(self, inputs, middle, outputs, layers, kernel, light, residual, affine):
        super().__init__()
        convolution = HGNetLightConv if light else HGNetConv
        self.layers = nn.ModuleList(
            convolution(width, middle, kernel, affine=affine) for width in (inputs,) + (middle,) * (layers - 1)
        )
        self.aggregation = nn.Sequential(
            HGNetConv(inputs + layers * middle, outputs // 2, 1, affine=affine),
            HGNetConv(outputs // 2, outputs, 1, affine=affine),
        )
        self.residual = residual

    def forward(self, state):
        features = [state]
        for layer in self.layers:
            features.append(layer(features[-1]))
        combined = self.aggregation(torch.cat(features, dim=1))
        return combined + state if self.residual else combined


class HGNetStage(nn.Sequential):
    def __init__(self, config, index):
        super().__init__()
        inputs = config.stage_in_channels[index]
        outputs = config.stage_out_channels[index]
        if config.stage_downsample[index]:
            self.downsample = HGNetConv(inputs, inputs, 3, groups=inputs, activation=None,
                                         stride=config.stage_downsample_strides[index])
        self.blocks = nn.Sequential(*(
            HGNetAggregationBlock(
                width, config.stage_mid_channels[index], outputs, config.stage_layers[index],
                config.stage_kernel_size[index], config.stage_light_block[index], residual=block_index != 0,
                affine=config.use_learnable_affine_block,
            )
            for block_index, width in enumerate((inputs,) + (outputs,) * (config.stage_blocks[index] - 1))
        ))


class HGNetV2Features(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stem = HGNetStem(config)
        self.stages = nn.ModuleList(HGNetStage(config, index) for index in range(len(config.stage_in_channels)))
        self.output_stage = config.output_stage

    def forward(self, pixels, output_hidden_states=False):
        state = self.stem(pixels)
        hidden_states = [state] if output_hidden_states else None
        for index, stage in enumerate(self.stages):
            state = stage(state)
            if index == self.output_stage:
                selected = state
                if hidden_states is None:
                    break
            if hidden_states is not None:
                hidden_states.append(state)
        return F.avg_pool2d(selected, (3, 2)), tuple(hidden_states) if hidden_states is not None else None


class PPOCRV5ServerRecForTextRecognition(PPOCRV5MobileRecForTextRecognition):
    config_class = PPOCRV5ServerRecConfig
    feature_extractor_class = HGNetV2Features
