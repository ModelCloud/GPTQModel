# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutput, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import can_return_tuple, torch_compilable_check

from ..native.llama.modeling_llama import LlamaModel
from .audio import OmniASRAudioModel
from .configuration import OmniASRConfig, OmniASRCTCConfig


class OmniASRCTCModel(PreTrainedModel):
    config_class = OmniASRCTCConfig
    main_input_name = "input_values"
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.audio_tower = OmniASRAudioModel(config.audio_config)
        self.post_init()

    def forward(self, input_values, padding_mask=None, **kwargs):
        return self.audio_tower(input_values, padding_mask=padding_mask, **kwargs)


class OmniASRForCTC(PreTrainedModel):
    config_class = OmniASRCTCConfig
    main_input_name = "input_values"
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.model = OmniASRCTCModel(config)
        self.ctc_head = nn.Linear(config.audio_config.hidden_size, config.vocab_size)
        self.post_init()

    @can_return_tuple
    def forward(self, input_values, padding_mask=None, labels=None, **kwargs):
        enc = self.model(input_values, padding_mask=padding_mask, return_dict=True, **kwargs)
        logits = self.ctc_head(enc.last_hidden_state)
        loss = None
        if labels is not None:
            valid_labels = labels >= 0
            batch, frames, _ = logits.shape
            lengths = (enc.attention_mask.sum(-1) if enc.attention_mask is not None else
                       torch.full((batch,), frames, dtype=torch.long, device=logits.device))
            loss = F.ctc_loss(logits.float().log_softmax(-1).transpose(0, 1), labels[valid_labels],
                              lengths, valid_labels.sum(-1), blank=self.config.blank_token_id,
                              reduction=self.config.ctc_loss_reduction, zero_infinity=self.config.ctc_zero_infinity)
        return CausalLMOutput(loss=loss, logits=logits, hidden_states=enc.hidden_states, attentions=enc.attentions)


@dataclass
class SpeechDecoderOutput(BaseModelOutputWithPast):
    audio_features: torch.Tensor | None = None


class OmniASRModel(PreTrainedModel):
    config_class = OmniASRConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.audio_tower = OmniASRAudioModel(config.audio_config)
        self.language_model = LlamaModel(config.text_config)
        self.multi_modal_projector = nn.Linear(config.audio_config.hidden_size, config.text_config.hidden_size)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    @can_return_tuple
    def get_audio_features(self, input_values, padding_mask=None, **kwargs):
        encoded = self.audio_tower(input_values, padding_mask=padding_mask, return_dict=True, **kwargs)
        features = self.multi_modal_projector(encoded.last_hidden_state)
        encoded.pooler_output = (features.flatten(0, 1) if encoded.attention_mask is None else
                                 features[encoded.attention_mask.bool()])
        return encoded

    @can_return_tuple
    def forward(self, input_ids=None, inputs_embeds=None, input_values=None, padding_mask=None, **kwargs):
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError("Provide exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        audio = None
        if input_values is not None:
            audio = self.get_audio_features(input_values, padding_mask, return_dict=True)
            if input_ids is None:
                token = self.get_input_embeddings().weight[self.config.audio_token_id]
                positions = (inputs_embeds == token).all(-1)
            else:
                positions = input_ids == self.config.audio_token_id
            features = audio.pooler_output.to(inputs_embeds)
            torch_compilable_check(positions.sum() == features.shape[0], "Audio feature count must match audio placeholder count")
            inputs_embeds = inputs_embeds.masked_scatter(positions.unsqueeze(-1), features)
        decoded = self.language_model(inputs_embeds=inputs_embeds, return_dict=True, **kwargs)
        return SpeechDecoderOutput(**decoded, audio_features=audio.last_hidden_state if audio is not None else None)


class OmniASRForConditionalGeneration(PreTrainedModel, GenerationMixin):
    config_class = OmniASRConfig
    _supports_sdpa = True
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = OmniASRModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_audio_features(self, *args, **kwargs):
        return self.model.get_audio_features(*args, **kwargs)

    @can_return_tuple
    def forward(self, input_ids=None, input_values=None, padding_mask=None, attention_mask=None,
                position_ids=None, cache=None, inputs_embeds=None, labels=None, use_cache=None,
                logits_to_keep=0, **kwargs):
        decoded = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds, input_values=input_values,
                             padding_mask=padding_mask, attention_mask=attention_mask, position_ids=position_ids,
                             cache=cache, use_cache=use_cache, return_dict=True, **kwargs)
        selection = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(decoded.last_hidden_state[:, selection, :])
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size,
                                  **kwargs) if labels is not None else None
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=decoded.cache,
                                      hidden_states=decoded.hidden_states, attentions=decoded.attentions)

    def prepare_inputs_for_generation(self, input_ids, is_first_iteration=False, **kwargs):
        model_inputs = super().prepare_inputs_for_generation(input_ids, is_first_iteration=is_first_iteration, **kwargs)
        if not is_first_iteration and model_inputs.get("cache") is not None:
            model_inputs.pop("input_values", None)
            model_inputs.pop("padding_mask", None)
        return model_inputs
