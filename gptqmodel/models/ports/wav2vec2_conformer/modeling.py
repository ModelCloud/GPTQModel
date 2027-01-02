# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Macaron Conformer encoder for the native Wav2Vec2 CTC pipeline."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FEATURE
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import encoder_eager_attn
from gptqmodel_torch.execution_traits import Objective
from gptqmodel_torch.nn import apply_rotary

from ..rotary import SPLIT_HALF, RotaryEmbedding
from ..runtime import (
    BaseModelOutput,
    GradientCheckpointingLayer,
    OutputRecorder,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..speech_to_text.modeling import Speech2TextMLP
from ..wav2vec2.modeling import (
    Wav2Vec2Encoder,
    Wav2Vec2ForAudioFrameClassification,
    Wav2Vec2ForCTC,
    Wav2Vec2ForSequenceClassification,
    Wav2Vec2Model,
)
from ..wav2vec2.xvector import XVectorModel
from .configuration import Wav2Vec2ConformerConfig


class Wav2Vec2ConformerRotaryEmbedding(RotaryEmbedding):
    layout = SPLIT_HALF
    # The released checkpoint supplies a rounded frequency table.
    inv_freq_persistent = True


class Wav2Vec2ConformerRelativePositions(nn.Module):
    def forward(self, state):
        frames, width = state.shape[1:]
        channels = torch.arange(0, width, 2, dtype=torch.float32, device=state.device)
        offsets = torch.arange(frames - 1, -frames, -1, device=state.device)
        phase = offsets[:, None] * (channels * (-math.log(10000.0) / width)).exp()
        return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2).to(state.dtype).unsqueeze(0)


class Wav2Vec2ConformerAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.attn_heads = config.attn_heads
        self.head_dim = width // self.attn_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = False
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.dropout = nn.Dropout(config.attention_dropout)
        self.rotary = config.position_mode == "rotary"
        if not self.rotary:
            self._init_relative_positions(config)

    def _init_relative_positions(self, config):
        self.bias_u = nn.Parameter(torch.empty(self.attn_heads, self.head_dim))
        self.bias_v = nn.Parameter(torch.empty(self.attn_heads, self.head_dim))
        self.relative_k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def split_heads(self, hidden_states):
        return hidden_states.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

    def relative_bias(self, q, positions):
        relative_k = self.split_heads(self.relative_k_proj(positions))
        all_offsets = (q + self.bias_v[:, None]) @ relative_k.transpose(-2, -1)
        frame = torch.arange(q.size(-2), device=q.device)
        offsets = q.size(-2) - 1 + frame[None, :] - frame[:, None]
        relative = all_offsets.gather(-1, offsets.expand(*all_offsets.shape[:-2], -1, -1))
        return relative.mul_(self.scaling)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        qk_input = hidden_states
        if self.rotary:
            cos, sin = position_embeddings
            qk_input = apply_rotary(self.split_heads(hidden_states), cos[:, None], sin[:, None])
            qk_input = qk_input.transpose(1, 2).reshape_as(hidden_states)
        q = self.split_heads(self.q(qk_input))
        k = self.split_heads(self.k(qk_input))
        v = self.split_heads(self.v(hidden_states))
        position_bias = None
        if not self.rotary:
            position_bias = self.relative_bias(q, position_embeddings)
            bias_u = getattr(self, "bias_u", None)
            if bias_u is not None:
                q = q + bias_u[:, None]
        attn = self.config.attention_plan.kernel or encoder_eager_attn
        context, weights = attn(
            self, q, k, v, attention_mask, scaling=self.scaling,
            dropout=self.dropout.p if self.training else 0.0,
            position_bias=position_bias, **kwargs,
        )
        return self.out(context.reshape_as(hidden_states)), weights


class Wav2Vec2ConformerConvolution(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        kernel = config.conformer_kernel
        self.layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.up_conv = nn.Conv1d(width, 2 * width, kernel_size=1, bias=False)
        self._init_depthwise(config, width, kernel)
        self.down_conv = nn.Conv1d(width, width, kernel_size=1, bias=False)
        self.activation = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.conformer_conv_dropout)

    def _init_depthwise(self, config, width, kernel):
        self.depth_conv = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width, bias=False)
        self.batchnorm = nn.BatchNorm1d(width)

    def _depthwise(self, state):
        return self.batchnorm(self.depth_conv(state))

    def forward(self, state, attention_mask=None):
        state = self.layernorm(state)
        if attention_mask is not None:
            state = state.masked_fill(~attention_mask[:, :, None].bool(), 0)
        state = F.glu(self.up_conv(state.transpose(1, 2)), dim=1)
        state = self.activation(self._depthwise(state))
        return self.dropout(self.down_conv(state)).transpose(1, 2)


class Wav2Vec2ConformerEncoderLayer(GradientCheckpointingLayer):
    attn_class = Wav2Vec2ConformerAttn
    convolution_class = Wav2Vec2ConformerConvolution

    def __init__(self, config, layer_idx):
        super().__init__()
        width, eps = config.hidden_size, config.layer_norm_eps
        self.mlp_before_layernorm = nn.LayerNorm(width, eps=eps)
        self.mlp_before = Speech2TextMLP(config)
        self.self_attn_layer_norm = nn.LayerNorm(width, eps=eps)
        self.self_attn = self.attn_class(config)
        self.conv = self.convolution_class(config)
        self.mlp_layernorm = nn.LayerNorm(width, eps=eps)
        self.mlp = Speech2TextMLP(config)
        self.final_layernorm = nn.LayerNorm(width, eps=eps)
        self.dropout = nn.Dropout(config.dropout)

    def _dropout_attn(self, attn):
        return self.dropout(attn)

    def forward(self, state, attention_mask=None, position_embeddings=None, conv_attention_mask=None, **kwargs):
        state = state + 0.5 * self.dropout(self.mlp_before(self.mlp_before_layernorm(state)))
        attn, _ = self.self_attn(self.self_attn_layer_norm(state), position_embeddings, attention_mask, **kwargs)
        state = state + self._dropout_attn(attn)
        state = state + self.conv(state, conv_attention_mask)
        state = state + 0.5 * self.dropout(self.mlp(self.mlp_layernorm(state)))
        return self.final_layernorm(state)


class Wav2Vec2ConformerEncoder(Wav2Vec2Encoder):
    config_class = Wav2Vec2ConformerConfig
    layer_class = Wav2Vec2ConformerEncoderLayer
    attn_features = Wav2Vec2Encoder.attn_features | {FEATURE.ATTN_SDPA}
    _can_record_outputs = {
        "hidden_states": Wav2Vec2ConformerEncoderLayer,
        "attentions": OutputRecorder(Wav2Vec2ConformerAttn, index=1, layer_name="self_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        # Both releases retain the frontend position convolution weights.
        # Relative and rotary attention use their own position encodings.
        if config.position_mode == "rotary":
            self.rotary_emb = Wav2Vec2ConformerRotaryEmbedding(config)
        else:
            self.relative_positions = Wav2Vec2ConformerRelativePositions()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Wav2Vec2ConformerAttn) and not module.rotary:
            init.xavier_uniform_(module.bias_u)
            init.xavier_uniform_(module.bias_v)

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, state, attention_mask=None, **kwargs):
        if attention_mask is not None:
            state = state.masked_fill(~attention_mask[:, :, None], 0)
        mask = create_bidirectional_mask(self.config, state, attention_mask)
        state = self.dropout(state)
        if self.config.position_mode == "rotary":
            positions = torch.arange(state.size(1), device=state.device)[None]
            embeddings = self.rotary_emb(state, positions)
        else:
            embeddings = self.relative_positions(state)
        for layer in self.layers:
            if self.training and self.config.layerdrop and torch.rand((), device=state.device) < self.config.layerdrop:
                continue
            state = layer(state, attention_mask=mask, position_embeddings=embeddings, **kwargs)
        return BaseModelOutput(last_hidden_state=self.layernorm(state))


class Wav2Vec2ConformerModel(Wav2Vec2Model):
    no_split_modules = ["Wav2Vec2ConformerEncoderLayer"]
    strict_fp32_patterns = ["rotary_emb"]
    _keys_to_ignore_on_load_missing = [r"^encoder\.rotary_emb\.inv_freq$"]
    config_class = Wav2Vec2ConformerConfig
    encoder_class = Wav2Vec2ConformerEncoder
    attn_features = Wav2Vec2Model.attn_features | {FEATURE.ATTN_SDPA}


class Wav2Vec2ConformerForCTC(Wav2Vec2ForCTC):
    objective = Objective.CTC
    config_class = Wav2Vec2ConformerConfig
    base_model_prefix = "wav2vec2_conformer"
    acoustic_model_class = Wav2Vec2ConformerModel
    attn_features = Wav2Vec2ForCTC.attn_features | {FEATURE.ATTN_SDPA}
    no_split_modules = ["Wav2Vec2ConformerEncoderLayer"]
    strict_fp32_patterns = ["rotary_emb"]
    _keys_to_ignore_on_load_missing = [r"^wav2vec2_conformer\.encoder\.rotary_emb\.inv_freq$"]


class Wav2Vec2ConformerForSequenceClassification(Wav2Vec2ForSequenceClassification):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = Wav2Vec2ConformerConfig
    base_model_prefix = "wav2vec2_conformer"
    acoustic_model_class = Wav2Vec2ConformerModel
    no_split_modules = ["Wav2Vec2ConformerEncoderLayer"]
    strict_fp32_patterns = ["rotary_emb"]
    _keys_to_ignore_on_load_missing = Wav2Vec2ConformerForCTC._keys_to_ignore_on_load_missing


class Wav2Vec2ConformerForAudioFrameClassification(Wav2Vec2ForAudioFrameClassification):
    config_class = Wav2Vec2ConformerConfig
    base_model_prefix = "wav2vec2_conformer"
    acoustic_model_class = Wav2Vec2ConformerModel
    no_split_modules = ["Wav2Vec2ConformerEncoderLayer"]
    strict_fp32_patterns = ["rotary_emb"]
    _keys_to_ignore_on_load_missing = Wav2Vec2ConformerForCTC._keys_to_ignore_on_load_missing


class Wav2Vec2ConformerForXVector(XVectorModel):
    config_class = Wav2Vec2ConformerConfig
    base_model_prefix = "wav2vec2_conformer"
    acoustic_model_class = Wav2Vec2ConformerModel
    no_split_modules = ["Wav2Vec2ConformerEncoderLayer"]
    strict_fp32_patterns = ["rotary_emb"]
    _keys_to_ignore_on_load_missing = Wav2Vec2ConformerForCTC._keys_to_ignore_on_load_missing
