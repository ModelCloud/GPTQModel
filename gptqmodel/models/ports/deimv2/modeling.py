# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DEIMv2 Nano detector with additive feature fusion and gated decoder updates."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.llama_layers import GatedMLP, LlamaRMSNorm

from ..d_fine.decoder import DFineDecoder, DFineDecoderLayer, RegressionHead
from ..d_fine.encoder import DFineConv, DFineHybridEncoder, RepBlock
from ..d_fine.modeling import DFineDetector, DFineForObjectDetection
from .configuration import Deimv2Config


class SplitResidual(nn.Module):
    def __init__(self, config, inputs, inner):
        super().__init__()
        self.conv1 = DFineConv(config, inputs, 2 * inner, 1, activate=True)
        self.bottlenecks = nn.Sequential(*(RepBlock(config, inner) for _ in range(round(3 * config.depth_mult))))
        self.conv2 = DFineConv(config, inner, inner, 3, activate=True)

    def forward(self, state):
        short, deep = self.conv1(state).chunk(2, dim=1)
        return self.conv2(short + self.bottlenecks(deep))


class SumFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.encoder_hidden_dim
        inner = int(config.hidden_expansion * width // 2)
        self.conv1 = DFineConv(config, width, 2 * width, 1, activate=True)
        self.csp_rep1 = SplitResidual(config, width, inner)
        self.csp_rep2 = SplitResidual(config, inner, inner)
        self.conv2 = DFineConv(config, 2 * (width + inner), width, 1, activate=True)

    def forward(self, state):
        first, second = self.conv1(state).chunk(2, dim=1)
        third = self.csp_rep1(second)
        fourth = self.csp_rep2(third)
        return self.conv2(torch.cat((first, second, third, fourth), dim=1))


class Deimv2Encoder(DFineHybridEncoder):
    fusion_class = SumFusion

    @staticmethod
    def combine(first, second):
        return first + second


class Deimv2MLP(GatedMLP):
    def forward(self, x):
        return super().forward(x, F.silu)


class Deimv2DecoderLayer(DFineDecoderLayer):
    norm_class = LlamaRMSNorm
    norm_eps = 1e-6

    @staticmethod
    def make_mlp(config):
        return Deimv2MLP(config.hidden_size, config.decoder_ffn_dim // 2, bias=True, linear=nn.Linear)


class QueryPositions(RegressionHead):
    activation = staticmethod(F.silu)


class Deimv2Decoder(DFineDecoder):
    layer_class = Deimv2DecoderLayer

    @staticmethod
    def make_position_head(width):
        return QueryPositions(4, width, width, 3)


class Deimv2Detector(DFineDetector):
    encoder_class = Deimv2Encoder
    decoder_class = Deimv2Decoder


class Deimv2ForObjectDetection(DFineForObjectDetection):
    config_class = Deimv2Config
    detector_class = Deimv2Detector
    _no_split_modules = ["DFineEncoderLayer", "Deimv2DecoderLayer"]
