# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SAN-M acoustic encoder and speech conditioning for the native Qwen3 decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import encoder_eager_attn
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.qwen3.modeling_qwen3 import Qwen3Model
from ..runtime import (
    BaseModelOutputWithPooling,
    GenerationMixin,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    create_bidirectional_mask,
    slice_logits_to_keep,
)
from .checkpoint import normalize_checkpoint
from .configuration import FunAsrNanoConfig


class FunAsrNanoAttn(nn.Module):
    def __init__(self, config, input_size, memory_kernel=None):
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.attn_heads = config.attn_heads
        self.head_dim = width // self.attn_heads
        self.kv_groups = 1
        self.is_causal = False
        self.scaling = self.head_dim ** -0.5
        self.dropout = config.attention_dropout
        self.memory_dropout = config.hidden_dropout
        self.q = nn.Linear(input_size, width)
        self.k = nn.Linear(input_size, width)
        self.v = nn.Linear(input_size, width)
        self.out = nn.Linear(width, width)
        self.memory = (
            nn.Conv1d(width, width, memory_kernel, padding="same", groups=width, bias=False)
            if memory_kernel is not None else None
        )

    def forward(self, states, attention_mask=None, input_features_mask=None, **kwargs):
        batch, frames, _ = states.shape
        q = self.q(states).unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)
        k = self.k(states).unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)
        values = self.v(states)
        v = values.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)
        attend = self.config.attention_plan.kernel or encoder_eager_attn
        context, _ = attend(
            self, q, k, v, attention_mask, scaling=self.scaling,
            dropout=self.dropout if self.training else 0.0, **kwargs,
        )
        states = self.out(context.reshape(batch, frames, -1))
        if self.memory is not None:
            values = values.masked_fill(~input_features_mask[..., None], 0)
            memory = values + self.memory(values.transpose(1, 2)).transpose(1, 2)
            states = states + F.dropout(memory, self.memory_dropout, self.training)
        return states


class FunAsrNanoMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act = ACT2FN[config.hidden_act]
        self.dropout = config.hidden_dropout

    def forward(self, states):
        hidden = F.dropout(self.act(self.up(states)), self.dropout, self.training)
        return F.dropout(self.down(hidden), self.dropout, self.training)


class FunAsrNanoBlock(nn.Module):
    def __init__(self, config, input_size, *, memory_kernel=None, normalize_output=False):
        super().__init__()
        width = config.hidden_size
        self.input_layernorm = nn.LayerNorm(input_size, eps=config.layer_norm_eps)
        self.post_attn_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.self_attn = FunAsrNanoAttn(config, input_size, memory_kernel)
        self.mlp = FunAsrNanoMLP(config)
        self.final_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps) if normalize_output else nn.Identity()
        self.attn_residual = input_size == width
        self.dropout = config.hidden_dropout

    def forward(self, states, attention_mask=None, input_features_mask=None):
        attended = self.self_attn(
            self.input_layernorm(states), attention_mask, input_features_mask
        )
        attended = F.dropout(attended, self.dropout, self.training)
        hidden = states + attended if self.attn_residual else attended
        return self.final_layernorm(hidden + self.mlp(self.post_attn_layernorm(hidden)))


class FunAsrNanoEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.input_size = config.input_size
        self.max_frames = config.max_position_embeddings - 1
        self.scale = math.sqrt(config.hidden_size)
        transcription_end = config.layers_hidden - config.timestamp_prediction_layers - 1
        self.layers = nn.ModuleList(
            FunAsrNanoBlock(
                config, config.input_size if index == 0 else config.hidden_size,
                memory_kernel=config.fsmn_kernel_size,
                normalize_output=index in (transcription_end, config.layers_hidden - 1),
            )
            for index in range(config.layers_hidden)
        )

    def forward(self, features, keep):
        if not 0 < features.shape[1] <= self.max_frames:
            raise ValueError(f"Fun-ASR-Nano requires between 1 and {self.max_frames} acoustic frames")
        parameter = self.layers[0].input_layernorm.weight
        features = features.to(parameter)
        bands = self.input_size // 2
        frequencies = torch.exp(
            torch.arange(bands, device=features.device, dtype=torch.float32) * (-math.log(10000) / max(1, bands - 1))
        )
        positions = torch.arange(1, features.shape[1] + 1, device=features.device)[:, None] * frequencies
        encoded_positions = torch.cat((positions.sin(), positions.cos()), dim=-1).to(features.dtype)
        states = features * self.scale + encoded_positions
        keep = keep.to(device=states.device, dtype=torch.bool)
        attention_mask = create_bidirectional_mask(self.config, states, keep)
        for layer in self.layers:
            states = layer(states, attention_mask, keep)
        return states


class FunAsrNanoAdaptor(nn.Module):
    def __init__(self, audio_config, config):
        super().__init__()
        self.config = config
        self.up = nn.Linear(audio_config.hidden_size, config.projector_hidden_size)
        self.down = nn.Linear(config.projector_hidden_size, config.hidden_size)
        self.act = ACT2FN[config.projector_hidden_act]
        self.layers = nn.ModuleList(FunAsrNanoBlock(config, config.hidden_size) for _ in range(config.layers_hidden))

    def forward(self, states, keep):
        states = self.down(self.act(self.up(states)))
        attention_mask = create_bidirectional_mask(self.config, states, keep)
        for layer in self.layers:
            states = layer(states, attention_mask)
        return states


class FunAsrNanoBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.audio_tower = FunAsrNanoEncoder(config.audio_config)
        self.multi_modal_projector = FunAsrNanoAdaptor(config.audio_config, config.adaptor_config)
        self.language_model = Qwen3Model(config.text_config)


class FunAsrNanoForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, mm_encoder_outputs=True)
    text_traits = PAGED_TEXT
    config_class = FunAsrNanoConfig
    base_model_prefix = "model"
    attn_features = SDPA
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}
    input_modalities = ("text", "audio")
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint)

    def __init__(self, config):
        super().__init__(config)
        for subconfig in (config.audio_config, config.adaptor_config, config.text_config):
            if subconfig.resolved_attn is None:
                subconfig.resolved_attn = config.resolved_attn
        self.model = FunAsrNanoBackbone(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.language_model.get_input_embeddings()

    @can_return_tuple
    def get_audio_features(self, input_features, input_features_mask):
        tower = self.model.audio_tower
        if input_features.ndim != 3 or input_features.shape[-1] != tower.input_size:
            raise ValueError(f"Expected acoustic features with shape (batch, frames, {tower.input_size})")
        if input_features_mask is None or input_features_mask.shape != input_features.shape[:2]:
            raise ValueError("Audio frame mask must match the first two feature dimensions")
        device = tower.layers[0].input_layernorm.weight.device
        keep = input_features_mask.to(device=device, dtype=torch.bool)
        if not keep.any(-1).all():
            raise ValueError("Every audio clip must contain at least one valid frame")
        encoded = tower(input_features, keep)
        projected = self.model.multi_modal_projector(encoded, keep)
        return BaseModelOutputWithPooling(last_hidden_state=encoded, pooler_output=projected[keep.to(projected.device)])

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, input_features=None, input_features_mask=None,
                position_ids=None, cache=None, inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0,
                mm_encoder_outputs=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply either input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        audio = (mm_encoder_outputs or {}).get("audio")
        if input_features is not None:
            if audio is not None:
                raise ValueError("Supply one audio representation")
            audio = self.get_audio_features(input_features, input_features_mask, return_dict=True)
        if audio is not None:
            if input_ids is None:
                marker = self.get_input_embeddings().weight[self.config.audio_token_id].to(inputs_embeds)
                slots = inputs_embeds.eq(marker).all(dim=-1)
            else:
                slots = input_ids.eq(self.config.audio_token_id)
            # Precomputed frames are flattened too. Check row boundaries before scattering.
            if input_features_mask is not None and (
                input_features_mask.ndim != 2
                or slots.shape[0] != input_features_mask.shape[0]
                or not torch.equal(slots.sum(-1), input_features_mask.to(slots.device).bool().sum(-1))
            ):
                raise ValueError("Each audio placeholder count must match the clip's valid frames")
            states = audio.pooler_output
            if slots.sum() != states.shape[0]:
                raise ValueError("Audio placeholder count must match the encoded audio frame count")
            inputs_embeds = inputs_embeds.masked_scatter(slots[..., None], states.to(inputs_embeds))
        text = self.model.language_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
            cache=cache, use_cache=use_cache, return_dict=True, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(text.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(
            logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs,
        )
        return MultimodalCausalLMOutputWithPast(
            loss=loss, logits=logits, cache=text.cache, hidden_states=text.hidden_states,
            attentions=text.attentions, audio_outputs=audio,
        )

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        cache = inputs.get("cache")
        if cache is not None and cache.get_seq_length():
            for key in ("input_features", "input_features_mask", "mm_encoder_outputs"):
                inputs.pop(key, None)
        return inputs
