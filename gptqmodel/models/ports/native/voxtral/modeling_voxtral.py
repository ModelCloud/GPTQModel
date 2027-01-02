# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Voxtral audio features and causal text generation."""
from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    GenerationMixin,
    can_return_tuple,
    capture_outputs,
    slice_logits_to_keep,
)
from ..auto import NativeModel, NativeModelBase
from ..whisper.modeling_whisper import WhisperEncoder
from .configuration_voxtral import VoxtralConfig, VoxtralEncoderConfig


class VoxtralEncoder(WhisperEncoder):
    encoder_inputs = EncoderInputTraits("input_features", ("attention_mask",))

    config_class = VoxtralEncoderConfig

    def __init__(self, config):
        super().__init__(config)
        self.avg_pooler = nn.AvgPool1d(2)

    def _init_weights(self, module):
        NativeModelBase._init_weights(self, module)

    def _get_feat_extract_output_lengths(self, input_lengths):
        encoded = (input_lengths + 1) // 2
        return encoded, encoded // 2

    @capture_outputs
    def forward(self, input_features, attention_mask=None, **kwargs):
        features = nn.functional.gelu(self.conv2(nn.functional.gelu(self.conv1(input_features)))).transpose(1, 2)
        state = nn.functional.dropout(features + self.embed_positions.weight, self.dropout, self.training)
        for layer in self.layers:
            if self.training and torch.rand(()) < self.layerdrop:
                continue
            state = layer(state, attention_mask=attention_mask, **kwargs)
        return BaseModelOutputWithPooling(last_hidden_state=self.layer_norm(state))


class VoxtralMultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.text_config.hidden_size
        self.linear_1 = nn.Linear(config.audio_config.intermediate_size, width, bias=False)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(width, width, bias=False)

    def forward(self, features):
        return self.linear_2(self.act(self.linear_1(features)))


@dataclass
class VoxtralModelOutputWithPast(BaseModelOutputWithPast):
    audio_hidden_states: torch.Tensor | None = None


class VoxtralModelBase(NativeModelBase):
    config_class = VoxtralConfig
    base_model_prefix = "model"
    attn_features = SDPA | FLASH
    supports_gradient_checkpointing = True


class VoxtralModel(VoxtralModelBase):
    encoder_class = VoxtralEncoder
    projector_class = VoxtralMultiModalProjector
    output_class = VoxtralModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.audio_tower = self.encoder_class(config.audio_config)
        self.language_model = NativeModel.build(config.text_config)
        self.multi_modal_projector = self.projector_class(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    @can_return_tuple
    def get_audio_features(self, input_features, **kwargs):
        audio = self.audio_tower(input_features, return_dict=True, **kwargs)
        frames = audio.last_hidden_state.reshape(-1, self.config.audio_config.intermediate_size)
        audio.pooler_output = self.multi_modal_projector(frames)
        return audio

    def _audio_placeholder_mask(self, input_ids, inputs_embeds):
        token_id = self.config.audio_token_id
        if input_ids is None:
            return inputs_embeds.eq(self.get_input_embeddings().weight[token_id]).all(-1)
        return input_ids.eq(token_id)

    def get_placeholder_mask(self, input_ids, inputs_embeds, audio_features):
        mask = self._audio_placeholder_mask(input_ids, inputs_embeds)
        if mask.sum() * inputs_embeds.size(-1) != audio_features.numel():
            raise ValueError("Audio token count does not match projected audio features")
        return mask.unsqueeze(-1)

    def _get_audio_features_for_prompt(self, input_features, input_ids, inputs_embeds, **kwargs):
        return self.get_audio_features(input_features, **kwargs)

    @can_return_tuple
    def forward(self, input_ids=None, input_features=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, use_cache=None, **kwargs):
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError("Supply tokens or token embeddings")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        features = None
        audio_args = {}
        if "input_features_mask" in kwargs:
            audio_args["input_features_mask"] = kwargs.pop("input_features_mask")
        if input_features is not None:
            features = self._get_audio_features_for_prompt(
                input_features, input_ids, inputs_embeds, **audio_args,
            ).pooler_output.to(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(self.get_placeholder_mask(input_ids, inputs_embeds, features), features)
        text = self.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
                                   cache=cache, use_cache=use_cache, **kwargs)
        return self.output_class(**text, audio_hidden_states=features)


class VoxtralForConditionalGeneration(VoxtralModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    model_class = VoxtralModel
    output_class = CausalLMOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.model = self.model_class(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_audio_features(self, *args, **kwargs):
        return self.model.get_audio_features(*args, **kwargs)

    @can_return_tuple
    def forward(self, input_ids=None, input_features=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, *,
                input_features_mask=None, **kwargs):
        audio_args = {}
        if input_features is not None and input_features_mask is not None:
            audio_args["input_features_mask"] = input_features_mask
        out = self.model(input_ids=input_ids, input_features=input_features, attention_mask=attention_mask,
                         position_ids=position_ids, cache=cache, inputs_embeds=inputs_embeds,
                         use_cache=use_cache, **audio_args, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab, **kwargs)
        extra = {"audio_hidden_states": out.audio_hidden_states} if "audio_hidden_states" in self.output_class.__dataclass_fields__ else {}
        return self.output_class(loss=loss, logits=logits, cache=out.cache, hidden_states=out.hidden_states, attentions=out.attentions, **extra)


__all__ = ["VoxtralEncoder", "VoxtralModelBase", "VoxtralModel", "VoxtralForConditionalGeneration"]
