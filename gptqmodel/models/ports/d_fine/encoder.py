# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""D-FINE's HGNet backbone and hybrid feature pyramid."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import encoder_eager_attn
from gptqmodel_torch.llama_layers import TwoProjectionMLP

from ..pp_ocrv5_mobile_rec.modeling import ConvNorm
from ..pp_ocrv5_server_rec.modeling import HGNetStage, HGNetStem
from ..runtime import ALL_ATTENTION_FUNCTIONS, GradientCheckpointingLayer


class FrozenBatchNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Buffer(torch.ones(channels))
        self.bias = nn.Buffer(torch.zeros(channels))
        self.running_mean = nn.Buffer(torch.zeros(channels))
        self.running_var = nn.Buffer(torch.ones(channels))

    def forward(self, pixels):
        scale = self.weight * torch.rsqrt(self.running_var + 1e-5)
        offset = self.bias - self.running_mean * scale
        return pixels * scale[None, :, None, None] + offset[None, :, None, None]


class DFineBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        backbone = config.backbone_config
        self.stem = HGNetStem(backbone)
        self.stages = nn.ModuleList(HGNetStage(backbone, index) for index in range(len(backbone.stage_blocks)))
        self.feature_stages = backbone.feature_stages
        if config.freeze_backbone_batch_norms:
            norms = [(name, layer.num_features) for name, layer in self.named_modules()
                     if isinstance(layer, nn.BatchNorm2d)]
            for name, width in norms:
                self.set_submodule(name, FrozenBatchNorm(width))

    def forward(self, pixels):
        features = []
        state = self.stem(pixels)
        for index, stage in enumerate(self.stages):
            state = stage(state)
            if index in self.feature_stages:
                features.append(state)
        return features


class DFineConv(ConvNorm):
    def __init__(self, config, inputs, outputs, kernel, *, stride=1, groups=1, activate=False):
        activation = config.activation_function if activate else None
        super().__init__(inputs, outputs, kernel, stride=stride, groups=groups, activation=activation)
        self.norm.eps = config.batch_norm_eps


class RepBlock(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.conv1 = DFineConv(config, width, width, 3)
        self.conv2 = DFineConv(config, width, width, 1)
        self.activation = ACT2FN[config.activation_function]

    def forward(self, state):
        return self.activation(self.conv1(state) + self.conv2(state))


class DFineCSP(nn.Module):
    def __init__(self, config, inputs, width):
        super().__init__()
        self.conv1 = DFineConv(config, inputs, width, 1, activate=True)
        self.conv2 = DFineConv(config, inputs, width, 1, activate=True)
        self.bottlenecks = nn.Sequential(*(RepBlock(config, width) for _ in range(round(3 * config.depth_mult))))

    def forward(self, state):
        return self.bottlenecks(self.conv1(state)) + self.conv2(state)


class DFineFeatureFusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.encoder_hidden_dim
        inner = int(config.hidden_expansion * width // 2)
        self.conv1 = DFineConv(config, 2 * width, 2 * width, 1, activate=True)
        self.csp_rep1 = DFineCSP(config, width, inner)
        self.conv2 = DFineConv(config, inner, inner, 3, activate=True)
        self.csp_rep2 = DFineCSP(config, inner, inner)
        self.conv3 = DFineConv(config, inner, inner, 3, activate=True)
        self.conv4 = DFineConv(config, 2 * (width + inner), width, 1, activate=True)

    def forward(self, state):
        first, second = self.conv1(state).chunk(2, dim=1)
        third = self.conv2(self.csp_rep1(second))
        fourth = self.conv3(self.csp_rep2(third))
        return self.conv4(torch.cat((first, second, third, fourth), dim=1))


class DFineDownsample(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.encoder_hidden_dim
        self.conv1 = DFineConv(config, width, width, 1)
        self.conv2 = DFineConv(config, width, width, 3, stride=2, groups=width)

    def forward(self, state):
        return self.conv2(self.conv1(state))


class DFineSelfAttn(nn.Module):
    def __init__(self, config, width, heads, dropout):
        super().__init__()
        self.config = config
        self.head_dim = width // heads
        self.is_causal = False
        self.attention_dropout = dropout
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def forward(self, states, position_embeddings=None):
        shifted = states if position_embeddings is None else states + position_embeddings

        return self._attend(shifted, shifted, states)

    def _attend(self, queries, keys, values, *, scaling=None, mask=None):
        def split(value):
            return value.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, encoder_eager_attn)
        context, _ = attend(
            self, split(self.q(queries)), split(self.k(keys)), split(self.v(values)),
            attention_mask=mask, scaling=self.head_dim ** -0.5 if scaling is None else scaling,
            dropout=self.attention_dropout if self.training else 0.0,
        )
        return self.out(context.flatten(-2))


class DFineFeedForward(TwoProjectionMLP):
    def __init__(self, width, inner, activation):
        super().__init__(width, inner, bias=True, linear=nn.Linear)
        self.act_fn = ACT2FN[activation]


class DFineEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        width = config.encoder_hidden_dim
        self.self_attn = DFineSelfAttn(config, width, config.encoder_attention_heads, config.dropout)
        self.input_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.pre_mlp_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.mlp = DFineFeedForward(width, config.encoder_ffn_dim, config.encoder_activation_function)
        self.dropout = nn.Dropout(config.dropout)
        self.normalize_before = config.normalize_before

    def forward(self, hidden_states, *, position_embeddings=None, **kwargs):
        attn_input = self.input_layernorm(hidden_states) if self.normalize_before else hidden_states
        state = hidden_states + self.dropout(self.self_attn(attn_input, position_embeddings))
        if self.normalize_before:
            state = self.pre_mlp_layernorm(state)
        else:
            state = self.input_layernorm(state)
        state = state + self.mlp(state)
        return state if self.normalize_before else self.pre_mlp_layernorm(state)


def position_grid(height, width, channels, temperature, source):
    math_dtype = torch.float32 if source.device.type == "mps" else torch.float64
    options = {"device": source.device, "dtype": math_dtype}
    quarter = channels // 4
    inverse = 1 / temperature ** (torch.arange(quarter, **options) / quarter)
    y = torch.arange(height, **options).repeat_interleave(width).outer(inverse)
    x = torch.arange(width, **options).repeat(height).outer(inverse)
    return torch.cat((y.sin(), y.cos(), x.sin(), x.cos()), dim=-1).to(source).unsqueeze(0)


class DFineHybridEncoder(nn.Module):
    fusion_class = DFineFeatureFusion

    @staticmethod
    def combine(first, second):
        return torch.cat((first, second), dim=1)

    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList(DFineEncoderLayer(config) for _ in range(config.encoder_layers))
        self.feature_index = config.encode_proj_layers[0]
        self.position_temperature = config.position_embedding_temperature
        self.eval_size = config.eval_size
        width = config.encoder_hidden_dim
        stages = config.num_feature_levels - 1
        self.lateral_convs = nn.ModuleList(DFineConv(config, width, width, 1) for _ in range(stages))
        self.fpn_blocks = nn.ModuleList(self.fusion_class(config) for _ in range(stages))
        self.downsample_convs = nn.ModuleList(DFineDownsample(config) for _ in range(stages))
        self.pan_blocks = nn.ModuleList(self.fusion_class(config) for _ in range(stages))

    def forward(self, features):
        selected = features[self.feature_index]
        batch, channels, height, width = selected.shape
        state = selected.flatten(2).transpose(1, 2)
        positions = None
        if self.training or self.eval_size is None:
            positions = position_grid(height, width, channels, self.position_temperature, state)
        for layer in self.layers:
            state = layer(state, position_embeddings=positions)
        features[self.feature_index] = state.transpose(1, 2).reshape(batch, channels, height, width).contiguous()

        pyramid = [features[-1]]
        for low, lateral, fusion in zip(reversed(features[:-1]), self.lateral_convs, self.fpn_blocks, strict=True):
            top = lateral(pyramid[-1])
            pyramid[-1] = top
            enlarged = F.interpolate(top, size=low.shape[-2:], mode="nearest")
            pyramid.append(fusion(self.combine(enlarged, low)))

        pan = [pyramid[-1]]
        for level, downsample, fusion in zip(reversed(pyramid[:-1]), self.downsample_convs, self.pan_blocks, strict=True):
            pan.append(fusion(self.combine(downsample(pan[-1]), level)))
        return pan
