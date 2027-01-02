# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Speech encoder and multimodal token prediction for GLM-ASR."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FLASH, SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    GradientCheckpointingLayer,
    can_return_tuple,
    capture_outputs,
)
from ..auto import NativeModelBase
from ..llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb, eager_attn_forward
from ..voxtral.modeling_voxtral import VoxtralForConditionalGeneration, VoxtralModel, VoxtralModelOutputWithPast
from .configuration_glmasr import GlmAsrConfig, GlmAsrEncoderConfig


class GlmAsrRotaryEmbedding(LlamaRotaryEmbedding):
    pass


class GlmAsrAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.config = config
        self.head_dim = width // config.attn_heads
        kv_width = config.kv_heads * self.head_dim
        self.kv_groups = config.attn_heads // config.kv_heads
        self.scaling = self.head_dim ** -0.5
        self.is_causal = False
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, kv_width, bias=False)
        self.v = nn.Linear(width, kv_width)
        self.out = nn.Linear(width, width)

    def forward(self, hidden_states, position_embeddings, **kwargs):
        def split(x):
            return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        query, key, value = [split(proj(hidden_states)) for proj in (self.q, self.k, self.v)]
        cos, sin = position_embeddings
        n = cos.size(-1)
        qrot, krot = apply_rotary_pos_emb(query[..., :n], key[..., :n], cos, sin)
        query = torch.cat((qrot, query[..., n:]), dim=-1)
        key = torch.cat((krot, key[..., n:]), dim=-1)
        attend = self.config.attention_plan.kernel or eager_attn_forward
        state, weights = attend(self, query, key, value, None, scaling=self.scaling,
                                dropout=self.config.attention_dropout if self.training else 0.0, **kwargs)
        return self.out(state.reshape_as(hidden_states)), weights


class GlmAsrMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, state):
        return self.down(self.act_fn(self.up(state)))


class GlmAsrEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.self_attn = GlmAsrAttn(config)
        self.mlp = GlmAsrMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size)

    def forward(self, hidden_states, position_embeddings, **kwargs):
        delta, _ = self.self_attn(self.input_layernorm(hidden_states), position_embeddings, **kwargs)
        state = hidden_states + delta
        return state + self.mlp(self.post_attn_layernorm(state))


class GlmAsrModelBase(NativeModelBase):
    config_class = GlmAsrConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    attn_features = SDPA | FLASH


class GlmAsrEncoder(GlmAsrModelBase):
    encoder_inputs = EncoderInputTraits("input_features")

    config_class = GlmAsrEncoderConfig
    _can_record_outputs = {"attentions": GlmAsrAttn, "hidden_states": GlmAsrEncoderLayer}

    def __init__(self, config):
        super().__init__(config)
        self.conv1 = nn.Conv1d(config.mel_bins, config.hidden_size, 3, padding=1)
        self.conv2 = nn.Conv1d(config.hidden_size, config.hidden_size, 3, stride=2, padding=1)
        self.layers = nn.ModuleList(GlmAsrEncoderLayer(config) for _ in range(config.layers_hidden))
        self.norm = nn.LayerNorm(config.hidden_size)
        self.rotary_emb = GlmAsrRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @capture_outputs
    def forward(self, input_features, **kwargs):
        state = F.gelu(self.conv2(F.gelu(self.conv1(input_features)))).transpose(1, 2)
        positions = torch.arange(state.size(1), device=state.device)[None]
        angles = self.rotary_emb(state, positions)
        for layer in self.layers:
            state = layer(state, angles, **kwargs)
        return BaseModelOutputWithPooling(last_hidden_state=self.norm(state))


class GlmAsrMultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.text_config.hidden_size
        self.linear_1 = nn.Linear(config.audio_config.intermediate_size, width * 2)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(width * 2, width)

    def forward(self, state):
        return self.linear_2(self.act(self.linear_1(state)))


@dataclass
class GlmAsrModelOutputWithPast(VoxtralModelOutputWithPast):
    pass


@dataclass
class GlmAsrCausalLMOutputWithPast(CausalLMOutputWithPast):
    audio_hidden_states: torch.Tensor | None = None


class GlmAsrModel(VoxtralModel, GlmAsrModelBase):
    config_class = GlmAsrConfig
    encoder_class = GlmAsrEncoder
    projector_class = GlmAsrMultiModalProjector
    output_class = GlmAsrModelOutputWithPast

    @can_return_tuple
    def get_audio_features(self, input_features, input_features_mask, **kwargs):
        output = self.audio_tower(input_features, return_dict=True, **kwargs)
        state = output.last_hidden_state.reshape(input_features.size(0), -1, self.config.audio_config.intermediate_size)
        projected = self.multi_modal_projector(state)
        lengths = ((input_features_mask.sum(-1) + 1) // 2) // 4
        keep = torch.arange(state.size(1), device=state.device)[None] < lengths[:, None]
        output.pooler_output = projected[keep]
        return output


class GlmAsrForConditionalGeneration(VoxtralForConditionalGeneration, GlmAsrModelBase):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = GlmAsrConfig
    model_class = GlmAsrModel
    output_class = GlmAsrCausalLMOutputWithPast
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}


__all__ = ["GlmAsrEncoder", "GlmAsrModelBase", "GlmAsrModel", "GlmAsrForConditionalGeneration"]
