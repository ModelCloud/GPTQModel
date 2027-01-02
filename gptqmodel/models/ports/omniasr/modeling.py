# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import ForwardTraits, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.visual_tokens import partition_media_groups, validate_media_groups

from ..ctc import greedy_ctc_output
from ..model_entry import TypedModelBase
from ..native.llama.modeling_llama import LlamaModel
from ..runtime import (
    BaseModelOutputWithPast,
    CausalLMOutput,
    CausalLMOutputWithPast,
    GenerationMixin,
    can_return_tuple,
)
from ..runtime.loss import ForCTCLoss
from .audio import OmniASRAudioModel
from .configuration import OmniASRConfig, OmniASRCTCConfig


class OmniASRCTCModel(TypedModelBase):
    config_class = OmniASRCTCConfig
    main_input_name = "input_values"
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.audio_tower = OmniASRAudioModel(config.audio_config)
        self.post_init()

    def forward(self, input_values, padding_mask=None, **kwargs):
        return self.audio_tower(input_values, padding_mask=padding_mask, **kwargs)


class OmniASRForCTC(TypedModelBase):
    forward_traits = ForwardTraits()
    objective = Objective.CTC
    config_class = OmniASRCTCConfig
    main_input_name = "input_values"
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.model = OmniASRCTCModel(config)
        self.ctc_head = nn.Linear(config.audio_config.hidden_size, config.vocab)
        self.post_init()

    def get_input_embeddings(self):
        return None

    def get_output_embeddings(self):
        return self.ctc_head

    @can_return_tuple
    def forward(self, input_values, padding_mask=None, labels=None, **kwargs):
        if labels is not None:
            kwargs["output_attention_mask"] = True
        enc = self.model(input_values, padding_mask=padding_mask, **kwargs)
        logits = self.ctc_head(enc.last_hidden_state)
        loss = None
        if labels is not None:
            lengths = (enc.attention_mask.sum(-1) if enc.attention_mask is not None
                       else logits.new_full((logits.size(0),), logits.size(1), dtype=torch.long))
            loss = ForCTCLoss(logits, labels, lengths, self.config.blank_token_id,
                              reduction=self.config.ctc_loss_reduction, zero_infinity=self.config.ctc_zero_infinity)
        return CausalLMOutput(loss=loss, logits=logits, hidden_states=enc.hidden_states, attentions=enc.attentions)

    @torch.no_grad()
    def generate(self, input_values=None, padding_mask=None, return_dict_in_generate=False,
                 compile_config=None, pad_token_id=None, *, inputs=None, **kwargs):
        if (input_values is None) == (inputs is None):
            raise ValueError("Supply the waveform exactly once using inputs or input_values")
        call = self if compile_config is None else self.get_compiled_call(compile_config)
        output = call(input_values if inputs is None else inputs, padding_mask=padding_mask, return_dict=True, **kwargs)
        return greedy_ctc_output(
            output, padding_mask, self.model.audio_tower.feature_mask, self.config.pad_token_id,
            return_dict_in_generate=return_dict_in_generate,
        )


@dataclass
class SpeechDecoderOutput(BaseModelOutputWithPast):
    audio_features: torch.Tensor | None = None


class OmniASRModel(TypedModelBase):
    config_class = OmniASRConfig
    attn_features = SDPA
    _CLIP_ERR = "Audio placeholders must respect clip boundaries in each prompt"
    _COUNT_ERR = "Audio feature count must match audio placeholder count"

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

    def _audio_positions(self, input_ids, inputs_embeds):
        if input_ids is not None and (input_ids.numel() > 0 or inputs_embeds is None):
            return input_ids == self.config.audio_token_id
        if inputs_embeds is None:
            raise ValueError("Provide exactly one of input_ids or inputs_embeds")
        token = self.get_input_embeddings().weight[self.config.audio_token_id].to(inputs_embeds)
        return (inputs_embeds == token).all(-1)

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
            positions = self._audio_positions(input_ids, inputs_embeds)
            features = audio.pooler_output.to(inputs_embeds)
            hidden = audio.last_hidden_state
            lengths = (hidden.new_full((hidden.size(0),), hidden.size(1), dtype=torch.long)
                       if audio.attention_mask is None else audio.attention_mask.bool().sum(-1))
            validate_media_groups(positions, lengths, self._CLIP_ERR, total_message=self._COUNT_ERR)
            inputs_embeds = inputs_embeds.masked_scatter(positions.unsqueeze(-1), features)
        decoded = self.language_model(inputs_embeds=inputs_embeds, return_dict=True, **kwargs)
        return SpeechDecoderOutput(**decoded, audio_features=audio.last_hidden_state if audio is not None else None)


class OmniASRForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    text_traits = PAGED_TEXT
    config_class = OmniASRConfig
    attn_features = SDPA
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = OmniASRModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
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
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab,
                                  **kwargs) if labels is not None else None
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=decoded.cache,
                                      hidden_states=decoded.hidden_states, attentions=decoded.attentions)

    def _expand_inputs_for_generation(self, expand_size=1, is_encoder_decoder=False, input_ids=None, **model_kwargs):
        if expand_size == 1 or model_kwargs.get("input_values") is None:
            return super()._expand_inputs_for_generation(expand_size, is_encoder_decoder, input_ids, **model_kwargs)
        input_values, padding_mask = model_kwargs.pop("input_values"), model_kwargs.pop("padding_mask", None)
        positions = self.model._audio_positions(input_ids, model_kwargs.get("inputs_embeds"))
        frames = input_values.size(-1)
        for k, s in zip(self.config.audio_config.conv_kernel, self.config.audio_config.conv_stride, strict=True):
            frames = (frames - k) // s + 1
        frames = max(frames, 0)
        lengths = (input_values.new_full((input_values.size(0),), frames, dtype=torch.long) if padding_mask is None
                   else self.model.audio_tower.feature_mask(padding_mask, frames).bool().sum(-1))
        counts = partition_media_groups(positions, lengths, self.model._CLIP_ERR, total_message=self.model._COUNT_ERR)
        input_ids, model_kwargs = super()._expand_inputs_for_generation(
            expand_size, is_encoder_decoder, input_ids, **model_kwargs)
        for key, tensor in (("input_values", input_values), ("padding_mask", padding_mask)):
            if tensor is not None:
                groups = [g.repeat(expand_size, *([1] * (g.ndim - 1))) for g in tensor.split(counts, dim=0) if g.size(0)]
                model_kwargs[key] = torch.cat(groups, dim=0) if groups else tensor[:0]
        return input_ids, model_kwargs

    def prepare_inputs_for_generation(self, input_ids, is_first_iteration=False, **kwargs):
        model_inputs = super().prepare_inputs_for_generation(input_ids, is_first_iteration=is_first_iteration, **kwargs)
        if not is_first_iteration and model_inputs.get("cache") is not None:
            model_inputs.pop("input_values", None)
            model_inputs.pop("padding_mask", None)
        return model_inputs
