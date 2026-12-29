# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Read cropped text lines with PP-LCNetV3 visual features and an SVTR neck."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import encoder_eager_attention
from gptqmodel_torch.llama_layers import TwoProjectionMLP

from ..model_entry import TypedModelBase
from ..runtime import ALL_ATTENTION_FUNCTIONS, BaseModelOutputWithNoAttention, can_return_tuple
from ..runtime import initialization as init
from .configuration import PPOCRV5MobileRecConfig


class ConvNorm(nn.Sequential):
    def __init__(self, inputs, outputs, kernel, *, stride=1, groups=1, activation=None, padding=None):
        spatial_kernel = (kernel, kernel) if isinstance(kernel, int) else tuple(kernel)
        super().__init__()
        if padding is None:
            padding = tuple(k // 2 for k in spatial_kernel)
        self.conv = nn.Conv2d(inputs, outputs, spatial_kernel, stride=stride, padding=padding,
                              groups=groups, bias=False)
        self.norm = nn.BatchNorm2d(outputs)
        if activation is not None:
            self.activation = ACT2FN[activation]


class ScalarAffine(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, features):
        return self.scale * features + self.bias


class RepConv(nn.Module):
    """Parallel convolution branches in the training-layout checkpoint."""

    def __init__(self, config, inputs, outputs, kernel, stride, groups):
        super().__init__()
        self.identity = nn.BatchNorm2d(inputs) if inputs == outputs and stride == 1 else None
        self.pointwise = ConvNorm(inputs, outputs, 1, stride=stride, groups=groups) if kernel > 1 else None
        self.branches = nn.ModuleList(
            ConvNorm(inputs, outputs, kernel, stride=stride, groups=groups) for _ in range(config.conv_symmetric_num)
        )
        self.affine = ScalarAffine()
        # A scalar stride of 2 disables activation in PP-LCNetV3. An anisotropic stride retains it.
        self.activate = stride != 2
        self.activation = ACT2FN[config.hidden_act]
        self.activation_affine = ScalarAffine()

    def forward(self, features):
        branches = (self.identity, self.pointwise, *self.branches)
        outputs = (branch(features) for branch in branches if branch is not None)
        state = next(outputs)
        for update in outputs:
            state = state + update
        state = self.affine(state)
        return self.activation_affine(self.activation(state)) if self.activate else state


class SqueezeExcitation(nn.Module):
    def __init__(self, width, reduction):
        super().__init__()
        self.reduce = nn.Conv2d(width, width // reduction, 1)
        self.expand = nn.Conv2d(width // reduction, width, 1)

    def forward(self, state):
        summary = F.adaptive_avg_pool2d(state, 1)
        return state * F.hardsigmoid(self.expand(F.relu(self.reduce(summary))))


class SeparableRepConv(nn.Sequential):
    def __init__(self, config, kernel, inputs, outputs, stride, squeeze):
        super().__init__()
        self.depthwise = RepConv(config, inputs, inputs, kernel, stride, inputs)
        if squeeze:
            self.squeeze = SqueezeExcitation(inputs, config.reduction)
        self.pointwise = RepConv(config, inputs, outputs, 1, 1, 1)


class PPLCNetV3Features(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stem = ConvNorm(3, config.channels_at(config.stem_channels), 3, stride=config.stem_stride)
        self.stages = nn.ModuleList(
            nn.Sequential(*(
                SeparableRepConv(config, kernel, config.channels_at(inputs), config.channels_at(outputs), stride, squeeze)
                for kernel, inputs, outputs, stride, squeeze in stage
            ))
            for stage in config.block_configs
        )

    def forward(self, pixels, output_hidden_states=False):
        state = self.stem(pixels.to(self.stem.conv.weight.dtype))
        hidden_states = [state] if output_hidden_states else None
        for stage in self.stages:
            state = stage(state)
            if hidden_states is not None:
                hidden_states.append(state)
        return F.avg_pool2d(state, (3, 2)), tuple(hidden_states) if hidden_states is not None else None


class SVTRAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.heads = config.attention_heads
        self.head_dim = width // self.heads
        self.scale = self.head_dim ** -0.5
        self.is_causal = False
        self.attention_dropout = config.attention_dropout
        self.fused_qkv = nn.Linear(width, 3 * width, bias=config.qkv_bias)
        self.out = nn.Linear(width, width)

    def forward(self, state, attention_mask=None, **kwargs):
        batch, tokens, width = state.shape
        qkv = self.fused_qkv(state).unflatten(-1, (3, self.heads, self.head_dim))
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, encoder_eager_attention
        )
        context, weights = attend(
            self, query, key, value, attention_mask=None, scaling=self.scale,
            dropout=self.attention_dropout if self.training else 0.0, **kwargs,
        )
        return self.out(context.reshape(batch, tokens, width)), weights


class SVTRMLP(TwoProjectionMLP):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size, bias=True, linear=nn.Linear)
        self.act_fn = ACT2FN[config.hidden_act]


class SVTRLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = SVTRAttention(config)
        self.pre_mlp_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = SVTRMLP(config)

    def forward(self, state, **kwargs):
        attention, _ = self.self_attn(self.input_layernorm(state), **kwargs)
        state = state + attention
        return state + self.mlp(self.pre_mlp_layernorm(state))


class SVTRNeck(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.backbone_config.output_channels
        bottleneck = width // 8
        hidden = config.hidden_size
        kernel = config.conv_kernel_size
        self.conv_block = nn.ModuleList((
            ConvNorm(width, bottleneck, kernel, activation="silu"),
            ConvNorm(bottleneck, hidden, 1, activation="silu"),
            ConvNorm(hidden, width, 1, activation="silu"),
            ConvNorm(2 * width, bottleneck, kernel, activation="silu"),
            ConvNorm(bottleneck, hidden, 1, activation="silu"),
        ))
        self.layers = nn.ModuleList(SVTRLayer(config) for _ in range(config.layers_hidden))
        self.layernorm = nn.LayerNorm(hidden, eps=config.layer_norm_eps)

    def forward(self, features, output_hidden_states=False):
        grid = self.conv_block[1](self.conv_block[0](features))
        state = grid.flatten(2).transpose(1, 2)
        hidden_states = [state] if output_hidden_states else None
        for layer in self.layers:
            state = layer(state)
            if hidden_states is not None:
                hidden_states.append(state)
        grid = self.layernorm(state).transpose(1, 2).reshape_as(grid)
        restored = self.conv_block[2](grid)
        combined = self.conv_block[3](torch.cat((features, restored), dim=1))
        state = self.conv_block[4](combined).squeeze(2).transpose(1, 2)
        if hidden_states is not None:
            # The public trace ends at the output of the entire SVTR neck.
            hidden_states[-1] = state
        return state, tuple(hidden_states) if hidden_states is not None else None


@dataclass
class PPOCRV5MobileRecOutput(BaseModelOutputWithNoAttention):
    head_hidden_states: tuple[torch.Tensor, ...] | None = None


class PPOCRV5MobileRecForTextRecognition(TypedModelBase):
    config_class = PPOCRV5MobileRecConfig
    feature_extractor_class = PPLCNetV3Features
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["SVTRLayer"]
    _keys_to_ignore_on_load_missing = ["num_batches_tracked"]

    def __init__(self, config):
        super().__init__(config)
        self.feature_extractor = self.feature_extractor_class(config.backbone_config)
        self.encoder = SVTRNeck(config)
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
        return PPOCRV5MobileRecOutput(
            last_hidden_state=probabilities, hidden_states=visual_states, head_hidden_states=encoder_states,
        )
