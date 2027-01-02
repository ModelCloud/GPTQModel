# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2-Audio acoustic encoder and audio-conditioned language model."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.log_mel_encoder import log_mel_embeddings
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutput,
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    GenerationMixin,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
)
from ..auto import NativeModel, NativeModelBase
from ..voxtral.modeling_voxtral import VoxtralEncoder
from .configuration_qwen2_audio import Qwen2AudioConfig, Qwen2AudioEncoderConfig


class Qwen2AudioEncoder(VoxtralEncoder):
    encoder_inputs = EncoderInputTraits("input_features", ("attention_mask",))

    config_class = Qwen2AudioEncoderConfig

    @capture_outputs
    def forward(self, input_features, attention_mask=None, **kwargs):
        state = log_mel_embeddings(input_features, self.conv1, self.conv2, self.embed_positions)
        state = F.dropout(state, self.dropout, self.training)
        for layer in self.layers:
            if self.training and torch.rand(()) < self.layerdrop:
                continue
            state = layer(state, attention_mask, **kwargs)
        state = self.avg_pooler(state.transpose(1, 2)).transpose(1, 2)
        return BaseModelOutput(last_hidden_state=self.layer_norm(state))


class Qwen2AudioMultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear = nn.Linear(config.audio_config.d_model, config.text_config.hidden_size)

    def forward(self, audio):
        return self.linear(audio)


@dataclass
class Qwen2AudioModelOutputWithPast(BaseModelOutputWithPast):
    attention_mask: torch.Tensor | None = None
    labels: torch.Tensor | None = None


@dataclass
class Qwen2AudioCausalLMOutputWithPast(CausalLMOutputWithPast):
    attention_mask: torch.Tensor | None = None


class Qwen2AudioModelBase(NativeModelBase):
    config_class = Qwen2AudioConfig
    base_model_prefix = "model"
    attn_features = SDPA
    supports_gradient_checkpointing = True


class Qwen2AudioModel(Qwen2AudioModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.audio_tower = Qwen2AudioEncoder(config.audio_config)
        self.multi_modal_projector = Qwen2AudioMultiModalProjector(config)
        self.language_model = NativeModel.build(config.text_config)
        self.padding_side = "left"
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def _merge_input_ids_with_audio_features(self, audio_features, num_audio_tokens, inputs_embeds, input_ids, attention_mask, labels):
        device = inputs_embeds.device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        num_audio_tokens = num_audio_tokens.to(device)
        batch = input_ids.size(0)
        valid = attention_mask.bool()
        markers = (input_ids == self.config.audio_token_index) & valid
        if markers.sum() != len(num_audio_tokens):
            raise ValueError("Each audio requires a placeholder")
        expanded = torch.ones_like(input_ids)
        expanded[markers] = num_audio_tokens.to(expanded)
        width = int(expanded.sum(-1).max())
        left = self.padding_side == "left"
        if batch > 1:
            left_pad = bool((attention_mask[:, 0] == 0).any())
            right_pad = bool((attention_mask[:, -1] == 0).any())
            if left_pad and right_pad:
                raise ValueError("Use consistent padding within an audio batch")
            if left_pad or right_pad:
                left = left_pad

        active_widths = expanded.masked_fill(~valid, 0)
        end = active_widths.cumsum(-1)
        starts = end - active_widths
        if left:
            starts = starts + width - end[:, -1:]

        mask = attention_mask.new_zeros(batch, width)
        ids = input_ids.new_full((batch, width), self.config.pad_token_id)
        merged = inputs_embeds.new_zeros(batch, width, inputs_embeds.size(-1))
        text_rows, text_columns = torch.where(valid & ~markers)
        text_dest = starts[text_rows, text_columns]
        merged[text_rows, text_dest] = inputs_embeds[text_rows, text_columns]
        ids[text_rows, text_dest] = input_ids[text_rows, text_columns]
        mask[text_rows, text_dest] = 1

        target = None
        if labels is not None:
            labels = labels.to(device)
            target = labels.new_full((batch, width), self.config.ignore_index)
            target[text_rows, text_dest] = labels[text_rows, text_columns]

        audio_rows, audio_columns = torch.where(markers)
        offsets = torch.arange(audio_features.size(1), device=device)
        audio_valid = offsets < num_audio_tokens[:, None]
        audio_dest = starts[audio_rows, audio_columns, None] + offsets
        active_rows = audio_rows[:, None].expand_as(audio_valid)[audio_valid]
        active_dest = audio_dest[audio_valid]
        merged[active_rows, active_dest] = audio_features.to(inputs_embeds)[audio_valid]
        mask[active_rows, active_dest] = 1
        positions = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)
        return merged, mask, target, positions, ids

    @can_return_tuple
    def forward(self, input_ids=None, input_features=None, attention_mask=None, feature_attention_mask=None,
                position_ids=None, cache=None, inputs_embeds=None, labels=None, use_cache=None, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
            if input_features is not None and input_ids.size(1) != 1:
                input_features = input_features.to(dtype=self.audio_tower.conv1.weight.dtype)
                lengths, pooled = self.audio_tower._get_feat_extract_output_lengths(feature_attention_mask.sum(-1))
                encoded_size = (input_features.size(-1) + 1) // 2
                valid = torch.arange(encoded_size, device=input_features.device)[None] < lengths[:, None]
                mask = create_bidirectional_mask(config=self.config.audio_config, inputs_embeds=input_features.new_empty(
                    input_features.size(0), encoded_size, 1), attention_mask=valid)
                audio = self.multi_modal_projector(self.audio_tower(input_features, attention_mask=mask).last_hidden_state)
                markers = input_ids == self.config.audio_token_index
                if not (markers[:, 1:] & markers[:, :-1]).any():
                    inputs_embeds, attention_mask, labels, position_ids, _ = self._merge_input_ids_with_audio_features(
                        audio, pooled, inputs_embeds, input_ids, attention_mask, labels)
                else:
                    features = audio[torch.arange(audio.size(1), device=audio.device)[None] < pooled[:, None]]
                    if features.size(0) != markers.sum():
                        raise ValueError("Audio token count does not match the encoded features")
                    inputs_embeds = inputs_embeds.masked_scatter(markers.unsqueeze(-1), features.to(inputs_embeds))
        text = self.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
                                   cache=cache, use_cache=use_cache, **kwargs)
        return Qwen2AudioModelOutputWithPast(**text, attention_mask=attention_mask, labels=labels)


class Qwen2AudioForConditionalGeneration(Qwen2AudioModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen2AudioModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, input_features=None, attention_mask=None, feature_attention_mask=None,
                position_ids=None, cache=None, inputs_embeds=None, labels=None, use_cache=None, **kwargs):
        result = self.model(input_ids=input_ids, input_features=input_features, attention_mask=attention_mask,
                            feature_attention_mask=feature_attention_mask, position_ids=position_ids, cache=cache,
                            inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache, **kwargs)
        logits = self.lm_head(result.last_hidden_state)
        loss = None
        if result.labels is not None:
            prediction, target = logits[:, :-1], result.labels[:, 1:]
            if result.attention_mask is not None:
                valid = result.attention_mask[:, 1:].bool()
                prediction, target = prediction[valid], target[valid]
            loss = F.cross_entropy(
                prediction.reshape(-1, logits.size(-1)), target.flatten(), ignore_index=self.config.ignore_index,
            )
        return Qwen2AudioCausalLMOutputWithPast(loss=loss, logits=logits, cache=result.cache, hidden_states=result.hidden_states,
                                               attentions=result.attentions, attention_mask=result.attention_mask)


__all__ = ["Qwen2AudioModelBase", "Qwen2AudioEncoder", "Qwen2AudioModel", "Qwen2AudioForConditionalGeneration"]
