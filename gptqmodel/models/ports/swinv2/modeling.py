# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.execution_traits import Objective

from ..backbone import BackboneOutput
from ..donut.modeling import (
    DonutPatchMerge,
    DonutVisionStage,
    ShiftedWindowLayer,
    WindowAttn,
)
from ..model_entry import TypedModelBase
from ..runtime import can_return_tuple
from ..runtime import initialization as init
from ..swin.checkpoint import normalize_checkpoint_state
from ..swin.modeling import SwinEncoder, SwinForImageClassification, SwinForMaskedImageModeling, SwinModel
from .checkpoint import checkpoint_key
from .configuration import Swinv2Config


def _configured_grid(config):
    image_size = config.image_size if isinstance(config.image_size, (list, tuple)) else (
        config.image_size, config.image_size
    )
    patch_size = config.patch_size if isinstance(config.patch_size, (list, tuple)) else (
        config.patch_size, config.patch_size
    )
    return image_size[0] // patch_size[0], image_size[1] // patch_size[1]


class Swinv2PositionBias(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.up = nn.Linear(2, 512)
        self.down = nn.Linear(512, heads, bias=False)

    def forward(self, radius, pretrained_window_size=0):
        axis = torch.arange(-radius, radius + 1, device=self.up.weight.device, dtype=torch.float32)
        coords = torch.cartesian_prod(axis, axis)
        if pretrained_window_size > 0:
            denominator = pretrained_window_size - 1
        elif radius > 0:
            denominator = radius
        else:
            denominator = None
        if denominator is not None and denominator > 0:
            coords = coords * (8 / denominator)
        coords = coords.sign() * torch.log2(1 + coords.abs()) / 3
        return self.down(self.up(coords.to(self.up.weight.dtype)).relu())


class Swinv2WindowAttn(WindowAttn):
    key_bias = False

    def __init__(self, config, width, heads, *, window_size=None, pretrained_window_size=0):
        super().__init__(config, width, heads, window_size=window_size)
        self.pretrained_window_size = pretrained_window_size
        self.logit_scale = nn.Parameter(torch.full((heads, 1, 1), math.log(10)))
        self.position_bias = Swinv2PositionBias(heads)

    def forward(self, windows, region_mask=None):
        query, key, value = (self._project(layer, windows) for layer in (self.q, self.k, self.v))
        scale = self.logit_scale.clamp_max(math.log(100)).exp()
        scores = (F.normalize(query, dim=-1) @ F.normalize(key, dim=-1).transpose(-2, -1)) * scale
        table = self.position_bias(self.window_size - 1, self.pretrained_window_size)
        index = self.position_index(windows.device)
        scores = scores + 16 * table[index].permute(2, 0, 1).sigmoid()
        if region_mask is not None:
            scores = (scores.unflatten(0, (-1, region_mask.size(0))) + region_mask[:, None]).flatten(0, 1)
        weights = self.dropout(scores.softmax(-1).to(value.dtype))
        hidden = (weights @ value).transpose(1, 2).flatten(-2)
        return self.dropout(self.out(hidden)), weights


class Swinv2Layer(ShiftedWindowLayer):
    attn_class = Swinv2WindowAttn
    runtime_shift_clamp = False

    def __init__(self, config, width, heads, *, shift, drop_path, input_resolution=None, pretrained_window_size=0):
        if input_resolution is None:
            input_resolution = _configured_grid(config)
        window_size = min(input_resolution[0], config.window_size)
        shift_size = config.window_size // 2 if shift and input_resolution[0] > config.window_size else 0
        super().__init__(
            config, width, heads, shift=shift, drop_path=drop_path, window_size=window_size, shift_size=shift_size,
            pretrained_window_size=pretrained_window_size,
        )
        self.post_self_attn_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.post_feedforward_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)

    def forward(self, hidden, height, width, *, always_partition=False, **kwargs):
        attn, weights = self.window_attn(hidden, height, width, always_partition)
        hidden = hidden + self.drop_path(self.post_self_attn_layernorm(attn))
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
    attn_features = SwinEncoder.attn_features - {FEATURE.ATTN_SDPA}

    def _stage_kwargs(self, config, index):
        grid = _configured_grid(config)
        pretrained_window_sizes = config.pretrained_window_sizes
        pretrained_window_size = 0 if pretrained_window_sizes is None else pretrained_window_sizes[index]
        return {
            "input_resolution": (grid[0] >> index, grid[1] >> index),
            "pretrained_window_size": pretrained_window_size,
        }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Swinv2WindowAttn):
            init.constant_(module.logit_scale, math.log(10))


def _normalize_checkpoint_state(state_dict):
    return normalize_checkpoint_state(state_dict, checkpoint_key)


class Swinv2Backbone(TypedModelBase):
    config_class = Swinv2Config
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = Swinv2Encoder.attn_features
    _normalize_checkpoint_state_dict = staticmethod(_normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.encoder = Swinv2Encoder(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.encoder.patch_embedding.proj

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, output_attentions=False, **kwargs):
        hidden, height, width = self.encoder.patch_embedding(pixel_values)
        states = [hidden] if output_hidden_states else []
        maps, attentions = [], []
        if 0 in self.config.out_indices:
            maps.append(hidden.transpose(1, 2).unflatten(-1, (height, width)))
        for index, stage in enumerate(self.encoder.stages, 1):
            # Capture each stage at its own resolution before merging neighboring patches.
            hidden, weights = stage.encode(hidden, height, width)
            if index in self.config.out_indices:
                maps.append(hidden.transpose(1, 2).unflatten(-1, (height, width)))
            if output_hidden_states:
                states.append(hidden)
            if output_attentions:
                attentions.append(weights)
            if stage.downsample is not None:
                hidden, height, width = stage.downsample(hidden, height, width)
        return BackboneOutput(tuple(maps), tuple(states) or None, tuple(attentions) or None)


class Swinv2Model(SwinModel):
    config_class = Swinv2Config
    encoder_class = Swinv2Encoder
    attn_features = SwinModel.attn_features - {FEATURE.ATTN_SDPA}
    _normalize_checkpoint_state_dict = staticmethod(_normalize_checkpoint_state)


class Swinv2ForImageClassification(SwinForImageClassification):
    objective = Objective.IMAGE_CLASSIFICATION
    config_class = Swinv2Config
    encoder_class = Swinv2Encoder
    attn_features = SwinForImageClassification.attn_features - {FEATURE.ATTN_SDPA}
    _normalize_checkpoint_state_dict = staticmethod(_normalize_checkpoint_state)


class Swinv2ForMaskedImageModeling(SwinForMaskedImageModeling):
    config_class = Swinv2Config
    encoder_class = Swinv2Encoder
    attn_features = SwinForMaskedImageModeling.attn_features - {FEATURE.ATTN_SDPA}
    _normalize_checkpoint_state_dict = staticmethod(_normalize_checkpoint_state)
