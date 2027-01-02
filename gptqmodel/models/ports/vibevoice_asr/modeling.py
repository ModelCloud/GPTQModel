# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Transcript generation over a native Qwen2 decoder."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.model_nodes import describe_multimodal_model, inherit_module_node
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.qwen2.modeling_qwen2 import Qwen2Model
from ..runtime import (
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    GenerationMixin,
    can_return_tuple,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .checkpoint import checkpoint_key
from .configuration import VibeVoiceAsrConfig
from .encoder import AudioResidualBlock, VibeVoiceAudioTower


@dataclass
class VibeVoiceAsrOutput(CausalLMOutputWithPast):
    audio_hidden_states: torch.Tensor | None = None


class VibeVoiceAsrModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.audio_tower = VibeVoiceAudioTower(config)
        self.language_model = Qwen2Model(config.text_config)


class VibeVoiceAsrForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    text_traits = PAGED_TEXT
    config_class = VibeVoiceAsrConfig
    base_model_prefix = "model"
    attn_features = SDPA
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        if config.text_config.resolved_attn is None:
            config.text_config.resolved_attn = config.resolved_attn
        self.model = VibeVoiceAsrModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()
        describe_multimodal_model(self, tower_paths={"model.language_model": "text", "model.audio_tower": "audio"})

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, AudioResidualBlock):
            init.constant_(module.mixer_scale, module.layer_scale_init)
            init.constant_(module.mlp_scale, module.layer_scale_init)

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        normalized = {}
        for name, value in state_dict.items():
            owner = checkpoint_key(name)
            if owner in normalized:
                raise ValueError(f"Multiple VibeVoice ASR tensors map to {owner!r}")
            normalized[owner] = value
        return normalized

    def get_input_embeddings(self):
        return self.model.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.language_model.set_input_embeddings(inherit_module_node(self.get_input_embeddings(), value))

    @can_return_tuple
    def get_audio_features(self, input_values, padding_mask=None, sample=True):
        tower = self.model.audio_tower
        acoustic, frames = tower(input_values, sample)
        if padding_mask is not None and padding_mask.shape != input_values.shape[::2]:
            raise ValueError("The VibeVoice ASR padding mask must describe every waveform sample")
        counts = None if padding_mask is None else (padding_mask.sum(-1) + tower.hop_length - 1) // tower.hop_length
        if counts is not None:
            valid_frames = torch.arange(frames.shape[1], device=counts.device) < counts[:, None]
            frames = frames[valid_frames.to(frames.device)]
        return BaseModelOutputWithPooling(last_hidden_state=acoustic, pooler_output=frames)

    @can_return_tuple
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
        input_values=None, padding_mask=None, sample=True, use_cache=None, labels=None, logits_to_keep=0, **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        audio = None
        if input_values is not None:
            if input_ids is None or input_values.shape[0] != input_ids.shape[0]:
                raise ValueError("Supply one waveform and its placeholder tokens per row")
            markers = input_ids.eq(self.config.audio_token_id)
            tower = self.model.audio_tower
            if padding_mask is None:
                counts = input_values.shape[-1] // tower.hop_length
            else:
                counts = (padding_mask.sum(-1) + tower.hop_length - 1) // tower.hop_length
                counts = counts.to(markers.device)
            if not torch.all(markers.sum(-1) == counts):
                raise ValueError("VibeVoice ASR audio placeholder counts must match encoded frames in each row")
            audio = self.get_audio_features(input_values, padding_mask=padding_mask, sample=sample)
            audio_states = audio.pooler_output.reshape(-1, inputs_embeds.shape[-1]).to(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(markers[..., None].to(inputs_embeds.device), audio_states)
        text = self.model.language_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
            cache=cache, use_cache=use_cache, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(text.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(
            logits=logits, labels=labels, vocab_size=self.config.text_config.vocab, **kwargs,
        )
        return VibeVoiceAsrOutput(
            loss=loss, logits=logits, cache=text.cache, hidden_states=text.hidden_states,
            attentions=text.attentions, audio_hidden_states=None if audio is None else audio.pooler_output,
        )

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        cache = inputs.get("cache")
        if cache is not None and cache.get_seq_length():
            inputs.pop("input_values", None)
            inputs.pop("padding_mask", None)
        return inputs
