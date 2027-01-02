# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LASR acoustic encoder using shared rotary, attention, and CTC primitives."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE, SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import softcapped_eager_attn
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import Objective
from gptqmodel_torch.nn import apply_rotary_pos_emb

from ..model_entry import TypedModelBase
from ..rotary import RotaryEmbedding
from ..runtime import (
    BaseModelOutput,
    GradientCheckpointingLayer,
    OutputRecorder,
    capture_outputs,
    create_bidirectional_padding_mask,
    merge_with_config_defaults,
)
from ..speech_to_text.modeling import Speech2TextMLP
from ..wav2vec2_bert.modeling import Wav2Vec2BertForCTC
from .configuration import LasrCTCConfig, LasrEncoderConfig


class LasrSubsampler(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        channels = config.subsampling_conv_channels
        geometry = (config.subsampling_conv_kernel_size, config.subsampling_conv_stride)
        self.input_projection = nn.Linear(config.mel_bins, width)
        self.conv_in = nn.Conv1d(width, width, *geometry)
        self.conv_out = nn.Conv1d(width, channels, *geometry)
        self.output_projection = nn.Linear(channels, width)

    def forward(self, features):
        state = self.input_projection(features.to(self.input_projection.weight)).relu().transpose(1, 2)
        state = self.conv_in(state).relu()
        state = self.conv_out(state).relu().transpose(1, 2)
        return self.output_projection(state)


class LasrAttn(nn.Module):
    is_causal = False
    kv_groups = 1

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5
        hidden = config.hidden_size
        attention_width = config.attn_heads * self.head_dim
        self.q = nn.Linear(hidden, attention_width, bias=config.attention_bias)
        self.k = nn.Linear(hidden, attention_width, bias=config.attention_bias)
        self.v = nn.Linear(hidden, attention_width, bias=config.attention_bias)
        self.out = nn.Linear(attention_width, hidden, bias=config.attention_bias)

    def forward(self, state, position_embeddings, attention_mask=None):
        q, k, v = (projection(state).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
                   for projection in (self.q, self.k, self.v))
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos.to(q.device), sin.to(q.device))
        attend = self.config.attention_plan.kernel or softcapped_eager_attn
        context, weights = attend(
            self, q, k, v, attention_mask, scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
        )
        return self.out(context.flatten(-2)), weights


class LasrConvolution(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        bias = config.convolution_bias
        self.up_conv = nn.Conv1d(width, 2 * width, 1, bias=bias)
        self.depth_conv = nn.Conv1d(width, width, config.conv_kernel_size, groups=width, padding="same", bias=bias)
        self.batchnorm = nn.BatchNorm1d(width, momentum=config.batch_norm_momentum)
        self.down_conv = nn.Conv1d(width, width, 1, bias=bias)
        self.activation = ACT2FN[config.activation_function]

    def forward(self, state, attention_mask):
        channels = F.glu(self.up_conv(state.transpose(1, 2)), dim=1)
        if attention_mask is not None:
            keep = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
            channels = channels.masked_fill(~keep.any(dim=-2), 0)
        return self.down_conv(self.activation(self.batchnorm(self.depth_conv(channels)))).transpose(1, 2)


class LasrEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.mlp_before_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=False)
        self.mlp_before = Speech2TextMLP(config, bias=config.attention_bias)
        self.self_attn_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=False)
        self.self_attn = LasrAttn(config)
        self.conv_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=False)
        self.conv = LasrConvolution(config)
        self.mlp_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=False)
        self.mlp = Speech2TextMLP(config, bias=config.attention_bias)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=False)
        self.mlp_weights = tuple(config.feed_forward_residual_weights)
        self.conv_weights = tuple(config.conv_residual_weights)

    def forward(self, state, attention_mask=None, position_embeddings=None, **kwargs):
        residual, update = self.mlp_weights
        state = residual * state + update * self.mlp_before(self.mlp_before_layernorm(state))
        attended, _ = self.self_attn(self.self_attn_layer_norm(state), position_embeddings, attention_mask)
        state = state + attended
        conv_residual, conv_update = self.conv_weights
        state = conv_residual * state + conv_update * self.conv(self.conv_layernorm(state), attention_mask)
        return self.final_layernorm(residual * state + update * self.mlp(self.mlp_layernorm(state)))


@dataclass
class LasrEncoderOutput(BaseModelOutput):
    attention_mask: torch.Tensor | None = None


class LasrEncoder(TypedModelBase):
    encoder_inputs = EncoderInputTraits("input_features", ("attention_mask", "output_attention_mask"))

    config_class = LasrEncoderConfig
    main_input_name = "input_features"
    input_modalities = ("audio",)
    supports_gradient_checkpointing = True
    attn_features = SDPA
    no_split_modules = ["LasrEncoderLayer"]
    _can_record_outputs = {
        "hidden_states": LasrEncoderLayer,
        "attentions": OutputRecorder(LasrAttn, index=1, layer_name="self_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        self.subsampler = LasrSubsampler(config)
        self.rotary_emb = RotaryEmbedding(config)
        self.layers = nn.ModuleList(LasrEncoderLayer(config) for _ in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.position_dropout = nn.Dropout(config.dropout_positions)
        self.post_init()

    def feature_lengths(self, lengths):
        for layer in (self.subsampler.conv_in, self.subsampler.conv_out):
            lengths = (lengths - layer.kernel_size[0]) // layer.stride[0] + 1
        return lengths.clamp(min=0)

    def feature_mask(self, mask, frames):
        return torch.arange(frames, device=mask.device) < self.feature_lengths(mask.sum(-1))[:, None]

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_features, attention_mask=None, output_attention_mask=False, **kwargs):
        minimum = 1 + (self.config.subsampling_conv_kernel_size - 1) * (self.config.subsampling_conv_stride + 1)
        if input_features.ndim != 3 or input_features.shape[0] == 0 or input_features.shape[1] < minimum:
            raise ValueError(f"LASR requires [batch, frames, channels] features with at least {minimum} frames")
        state = self.subsampler(input_features)
        positions = torch.arange(state.size(1), device=state.device)[None]
        cos, sin = self.rotary_emb(state, positions)
        state = self.dropout(state)
        tables = self.position_dropout(cos), self.position_dropout(sin)
        keep = None if attention_mask is None else self.feature_mask(attention_mask, state.size(1))
        bias = create_bidirectional_padding_mask(self.config, state, keep)
        for layer in self.layers:
            if self.training and self.config.layerdrop > 0 and torch.rand(()) < self.config.layerdrop:
                continue
            state = layer(state, attention_mask=bias, position_embeddings=tables, **kwargs)
        output_mask = keep.to(torch.int32) if output_attention_mask and keep is not None else None
        return LasrEncoderOutput(last_hidden_state=self.final_layernorm(state), attention_mask=output_mask)


class LasrCTCHead(nn.Conv1d):
    def forward(self, state):
        return super().forward(state.transpose(1, 2)).transpose(1, 2)


class LasrForCTC(Wav2Vec2BertForCTC):
    objective = Objective.CTC
    config_class = LasrCTCConfig
    base_model_prefix = "encoder"
    main_input_name = "input_features"
    input_modalities = ("audio",)
    no_split_modules = ["LasrEncoderLayer"]
    attn_features = Wav2Vec2BertForCTC.attn_features | {FEATURE.ATTN_SDPA}

    def __init__(self, config):
        TypedModelBase.__init__(self, config)
        self.encoder = LasrEncoder(config.encoder_config)
        self.dropout = nn.Identity()
        self.lm_head = LasrCTCHead(config.encoder_config.hidden_size, config.vocab, 1)
        self.post_init()
