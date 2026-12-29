# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..donut.modeling import (
    DonutPatchMerge,
    DonutVisionStage,
    ShiftedWindowLayer,
    WindowAttention,
)
from ..runtime import initialization as init
from ..swin.checkpoint import normalize_checkpoint_state
from ..swin.modeling import SwinEncoder, SwinForImageClassification
from .checkpoint import checkpoint_key
from .configuration import Swinv2Config


class Swinv2PositionBias(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.up = nn.Linear(2, 512)
        self.down = nn.Linear(512, heads, bias=False)

    def forward(self, radius):
        axis = torch.arange(-radius, radius + 1, device=self.up.weight.device, dtype=torch.float32)
        coords = torch.cartesian_prod(axis, axis) * (8 / radius)
        coords = coords.sign() * torch.log2(1 + coords.abs()) / 3
        return self.down(self.up(coords.to(self.up.weight.dtype)).relu())


class Swinv2WindowAttention(WindowAttention):
    key_bias = False

    def __init__(self, config, width, heads):
        super().__init__(config, width, heads)
        self.logit_scale = nn.Parameter(torch.full((heads, 1, 1), math.log(10)))
        self.position_bias = Swinv2PositionBias(heads)

    def forward(self, windows, region_mask=None):
        query, key, value = (self._project(layer, windows) for layer in (self.q, self.k, self.v))
        scale = self.logit_scale.clamp_max(math.log(100)).exp()
        scores = (F.normalize(query, dim=-1) @ F.normalize(key, dim=-1).transpose(-2, -1)) * scale
        table = self.position_bias(self.window_size - 1)
        index = self.position_index(windows.device)
        scores = scores + 16 * table[index].permute(2, 0, 1).sigmoid()
        if region_mask is not None:
            scores = (scores.unflatten(0, (-1, region_mask.size(0))) + region_mask[:, None]).flatten(0, 1)
        weights = self.dropout(scores.softmax(-1))
        hidden = (weights @ value).transpose(1, 2).flatten(-2)
        return self.dropout(self.out(hidden)), weights


class Swinv2Layer(ShiftedWindowLayer):
    attention_class = Swinv2WindowAttention

    def __init__(self, config, width, heads, *, shift, drop_path):
        super().__init__(config, width, heads, shift=shift, drop_path=drop_path)
        self.post_self_attn_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.post_feedforward_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)

    def forward(self, hidden, height, width, *, always_partition=False, **kwargs):
        attention, weights = self.window_attention(hidden, height, width, always_partition)
        hidden = hidden + self.drop_path(self.post_self_attn_layernorm(attention))
        return hidden + self.drop_path(self.post_feedforward_layernorm(self.mlp(hidden))), weights


class Swinv2PatchMerge(DonutPatchMerge):
    norm_multiplier = 2

    def reduce(self, merged):
        return self.norm(self.reduction(merged))


class Swinv2Stage(DonutVisionStage):
    layer_class = Swinv2Layer
    merge_class = Swinv2PatchMerge


class Swinv2Encoder(SwinEncoder):
    config_class = Swinv2Config
    stage_class = Swinv2Stage
    _supports_sdpa = False

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Swinv2WindowAttention):
            init.constant_(module.logit_scale, math.log(10))


class Swinv2ForImageClassification(SwinForImageClassification):
    config_class = Swinv2Config
    encoder_class = Swinv2Encoder
    _supports_sdpa = False

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, checkpoint_key)
