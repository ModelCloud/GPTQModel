# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Speech encoder and multimodal token prediction for GLM-ASR."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPooling, CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import can_return_tuple
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from ..llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb, eager_attention_forward
from ..voxtral.modeling_voxtral import VoxtralForConditionalGeneration, VoxtralModel, VoxtralModelOutputWithPast
from .configuration_glmasr import GlmAsrConfig, GlmAsrEncoderConfig


class GlmAsrRotaryEmbedding(LlamaRotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config, **kwargs):
        width = int((config.hidden_size // config.num_attention_heads) * config.rope_parameters["partial_rotary_factor"])
        powers = torch.arange(0, width, 2, device=kwargs.get("device")).float() / width
        return (config.rope_parameters["rope_theta"] ** powers).reciprocal(), 1.0


class GlmAsrAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.config = config
        self.head_dim = width // config.num_attention_heads
        kv_width = config.num_key_value_heads * self.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.is_causal = False
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, kv_width, bias=False)
        self.v_proj = nn.Linear(width, kv_width)
        self.o_proj = nn.Linear(width, width)

    def forward(self, hidden_states, position_embeddings, **kwargs):
        def split(x):
            return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        query, key, value = [split(proj(hidden_states)) for proj in (self.q_proj, self.k_proj, self.v_proj)]
        cos, sin = position_embeddings
        n = cos.size(-1)
        qrot, krot = apply_rotary_pos_emb(query[..., :n], key[..., :n], cos, sin)
        query = torch.cat((qrot, query[..., n:]), dim=-1)
        key = torch.cat((krot, key[..., n:]), dim=-1)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        state, weights = attend(self, query, key, value, None, scaling=self.scaling,
                                dropout=self.config.attention_dropout if self.training else 0.0, **kwargs)
        return self.o_proj(state.reshape_as(hidden_states)), weights


class GlmAsrMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, state):
        return self.fc2(self.act_fn(self.fc1(state)))


class GlmAsrEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.self_attn = GlmAsrAttention(config)
        self.mlp = GlmAsrMLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size)

    def forward(self, hidden_states, position_embeddings, **kwargs):
        delta, _ = self.self_attn(self.input_layernorm(hidden_states), position_embeddings, **kwargs)
        state = hidden_states + delta
        return state + self.mlp(self.post_attention_layernorm(state))


class GlmAsrPreTrainedModel(NativePreTrainedModel):
    config_class = GlmAsrConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True


class GlmAsrEncoder(GlmAsrPreTrainedModel):
    config_class = GlmAsrEncoderConfig
    _can_record_outputs = {"attentions": GlmAsrAttention, "hidden_states": GlmAsrEncoderLayer}

    def __init__(self, config):
        super().__init__(config)
        self.conv1 = nn.Conv1d(config.num_mel_bins, config.hidden_size, 3, padding=1)
        self.conv2 = nn.Conv1d(config.hidden_size, config.hidden_size, 3, stride=2, padding=1)
        self.layers = nn.ModuleList(GlmAsrEncoderLayer(config) for _ in range(config.num_hidden_layers))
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


class GlmAsrModel(VoxtralModel, GlmAsrPreTrainedModel):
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

    def forward(self, input_ids=None, input_features=None, input_features_mask=None, attention_mask=None, position_ids=None,
                cache=None, inputs_embeds=None, use_cache=None, **kwargs):
        return super().forward(input_ids, input_features, attention_mask, position_ids, cache, inputs_embeds, use_cache,
                               input_features_mask=input_features_mask, **kwargs)


class GlmAsrForConditionalGeneration(VoxtralForConditionalGeneration, GlmAsrPreTrainedModel):
    config_class = GlmAsrConfig
    model_class = GlmAsrModel
    output_class = GlmAsrCausalLMOutputWithPast
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def forward(self, input_ids=None, input_features=None, input_features_mask=None, attention_mask=None, position_ids=None,
                cache=None, inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        return super().forward(input_ids, input_features, attention_mask, position_ids, cache, inputs_embeds, labels, use_cache,
                               logits_to_keep, input_features_mask=input_features_mask, **kwargs)


__all__ = ["GlmAsrEncoder", "GlmAsrPreTrainedModel", "GlmAsrModel", "GlmAsrForConditionalGeneration"]
