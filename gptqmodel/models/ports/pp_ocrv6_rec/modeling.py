# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Convolutional text-line features with the PP-OCRv6 recognition necks."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE

from ..model_entry import TypedModelBase
from ..pp_ocrv5_mobile_rec.modeling import ConvNorm, ScalarAffine, SqueezeExcitation, SVTRLayer
from ..runtime import BaseModelOutputWithNoAttention, can_return_tuple
from ..runtime import initialization as init
from .configuration import PPOCRV6SmallRecConfig, PPOCRV6TinyRecConfig


class LargeStem(nn.Module):
    def __init__(self, config):
        super().__init__()
        inputs, middle, outputs = config.stem_channels
        entry_stride, reduce_stride, expand_stride, merge_stride, out_stride = config.stem_strides
        activation = config.hidden_act
        self.entry = ConvNorm(inputs, middle, 3, stride=entry_stride, activation=activation)
        self.branch_reduce = ConvNorm(middle, middle // 2, 2, stride=reduce_stride, activation=activation, padding=0)
        self.branch_expand = ConvNorm(middle // 2, middle, 2, stride=expand_stride, activation=activation, padding=0)
        self.merge = ConvNorm(2 * middle, middle, 3, stride=merge_stride, activation=activation)
        self.out = ConvNorm(middle, outputs, 1, stride=out_stride, activation=activation)
        if config.use_learnable_affine_block and activation:
            for block in (self.entry, self.branch_reduce, self.branch_expand, self.merge, self.out):
                block.activation_affine = ScalarAffine()

    def forward(self, pixels):
        shared = F.pad(self.entry(pixels.to(self.entry.conv.weight.dtype)), (0, 1, 0, 1))
        branch = self.branch_expand(F.pad(self.branch_reduce(shared), (0, 1, 0, 1)))
        pooled = F.max_pool2d(shared, 2, 1, ceil_mode=True)
        return self.out(self.merge(torch.cat((pooled, branch), dim=1)))


class SmallStem(nn.Sequential):
    def __init__(self, config):
        super().__init__()
        inputs, middle, outputs = config.stem_channels
        self.first = ConvNorm(inputs, middle, 3, stride=2)
        self.activation = nn.GELU()
        self.second = ConvNorm(middle, outputs, 3, stride=2)

    def forward(self, pixels):
        return super().forward(pixels.to(self.first.conv.weight.dtype))


class SpatialChannelBlock(nn.Module):
    def __init__(self, kernel, inputs, outputs, stride, squeeze, reduction):
        super().__init__()
        self.residual = inputs == outputs and stride == 1
        if self.residual:
            self.depthwise = nn.Conv2d(inputs, inputs, kernel, padding=kernel // 2, groups=inputs)
        else:
            self.depthwise = ConvNorm(inputs, inputs, kernel, stride=stride, groups=inputs)
        self.squeeze = SqueezeExcitation(inputs, reduction) if squeeze else nn.Identity()
        self.up = ConvNorm(inputs, 2 * inputs, 1)
        self.down = ConvNorm(2 * inputs, outputs, 1)

    def forward(self, features):
        spatial = self.squeeze(self.depthwise(features))
        channels = self.down(F.gelu(self.up(spatial)))
        return spatial + channels if self.residual else channels


class PPLCNetV4Features(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stem = (LargeStem if config.stem_type == "large" else SmallStem)(config)
        self.stages = nn.ModuleList(
            nn.Sequential(*(SpatialChannelBlock(*block, config.reduction) for block in stage))
            for stage in config.block_configs
        )
        self.output_stage = config.out_indices[-1]

    def forward(self, pixels, trace):
        state = self.stem(pixels)
        hidden_states = [state] if trace else None
        for index, stage in enumerate(self.stages, 1):
            state = stage(state)
            if index == self.output_stage:
                features = state
            if hidden_states is not None:
                hidden_states.append(state)
        return F.avg_pool2d(features, (3, 2)), tuple(hidden_states) if trace else None


class SVTRResidualNeck(nn.Module):
    def __init__(self, config):
        super().__init__()
        inputs = config.backbone_config.output_channels
        hidden = config.hidden_size
        self.conv_block = nn.ModuleList((
            ConvNorm(inputs, hidden, 1, activation=config.hidden_act),
            ConvNorm(inputs, hidden, 1, activation=config.hidden_act),
            ConvNorm(hidden, hidden, config.conv_kernel_size, groups=hidden, activation=config.hidden_act),
        ))
        self.layers = nn.ModuleList(SVTRLayer(config) for _ in range(config.layers_hidden))
        self.layernorm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)

    def forward(self, features, trace):
        residual, reduce, local = self.conv_block
        grid = reduce(features)
        state = (grid + local(grid)).flatten(2).transpose(1, 2)
        hidden_states = [state] if trace else None
        for layer in self.layers:
            state = layer(state)
            if hidden_states is not None:
                hidden_states.append(state)
        grid = self.layernorm(state).transpose(1, 2).reshape_as(grid)
        state = (grid + residual(features)).squeeze(2).transpose(1, 2)
        if hidden_states is not None:
            hidden_states[-1] = state
        return state, tuple(hidden_states) if trace else None


class TemporalConv(nn.Sequential):
    def __init__(self, width, kernel, groups):
        super().__init__()
        self.conv = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=groups, bias=False)
        self.norm = nn.BatchNorm1d(width)
        self.activation = nn.Hardswish()


class TemporalProjection(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.projection = nn.Linear(width, hidden)

    def forward(self, state, **kwargs):
        # Layer replay shares its input interface with the attention-backed neck.
        return self.projection(state)


class TemporalNeck(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.backbone_config.output_channels
        self.conv_block = nn.Sequential(TemporalConv(width, 5, width), TemporalConv(width, 1, 1))
        self.layers = nn.ModuleList((TemporalProjection(width, config.hidden_size),))

    def forward(self, features, trace):
        state = self.conv_block(features.squeeze(2)).transpose(1, 2)
        return self.layers[0](state), None


@dataclass
class PPOCRV6SmallRecOutput(BaseModelOutputWithNoAttention):
    head_hidden_states: tuple[torch.Tensor, ...] | None = None


class _PPOCRV6RecForTextRecognition(TypedModelBase):
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _keys_to_ignore_on_load_missing = ["num_batches_tracked"]

    def __init__(self, config):
        super().__init__(config)
        self.feature_extractor = PPLCNetV4Features(config.backbone_config)
        self.encoder = self.encoder_class(config)
        self.ctc_head = nn.Linear(config.hidden_size, config.vocab)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, ScalarAffine):
            init.ones_(module.scale)
            init.zeros_(module.bias)

    def get_input_embeddings(self):
        return None

    def get_output_embeddings(self):
        return self.ctc_head

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=None, **kwargs):
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        features, visual_states = self.feature_extractor(pixel_values, trace)
        state, encoder_states = self.encoder(features, trace)
        logits = self.ctc_head(state)
        probabilities = logits.softmax(dim=-1, dtype=torch.float32).to(logits.dtype)
        return self._recognition_output(probabilities, visual_states, encoder_states)

    def _recognition_output(self, probabilities, visual_states, encoder_states):
        return BaseModelOutputWithNoAttention(last_hidden_state=probabilities, hidden_states=visual_states)


class PPOCRV6SmallRecForTextRecognition(_PPOCRV6RecForTextRecognition):
    config_class = PPOCRV6SmallRecConfig
    encoder_class = SVTRResidualNeck
    attn_features = _PPOCRV6RecForTextRecognition.attn_features | {FEATURE.ATTN_SDPA}
    no_split_modules = ["SVTRLayer"]

    def _recognition_output(self, probabilities, visual_states, encoder_states):
        return PPOCRV6SmallRecOutput(
            last_hidden_state=probabilities, hidden_states=visual_states, head_hidden_states=encoder_states,
        )


class PPOCRV6TinyRecForTextRecognition(_PPOCRV6RecForTextRecognition):
    config_class = PPOCRV6TinyRecConfig
    encoder_class = TemporalNeck
    no_split_modules = ["TemporalProjection"]
