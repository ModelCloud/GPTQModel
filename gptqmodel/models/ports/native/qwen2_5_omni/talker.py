# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2.5 Omni autoregressive speech-token decoder."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import CausalLMOutputWithPast, GenerationMixin, can_return_tuple
from .._qwen2_multimodal import MultimodalTextModel
from .base import Qwen2_5OmniModelBase, Qwen2_5OmniModelBaseForConditionalGeneration
from .configuration_qwen2_5_omni import Qwen2_5OmniTalkerConfig


@dataclass
class Qwen2_5OmniTalkerCausalLMOutputWithPast(CausalLMOutputWithPast):
    thinker_reply_part: torch.Tensor | None = None


class Qwen2_5OmniTalkerModel(MultimodalTextModel, Qwen2_5OmniModelBase):
    config_class = Qwen2_5OmniTalkerConfig

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.embedding_size, config.pad_token_id)
        self.post_init()


class Qwen2_5OmniTalkerForConditionalGeneration(Qwen2_5OmniModelBaseForConditionalGeneration, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = Qwen2_5OmniTalkerConfig

    def __init__(self, config):
        super().__init__(config)
        self.thinker_to_talker_proj = nn.Linear(config.embedding_size, config.hidden_size)
        self.model = Qwen2_5OmniTalkerModel(config)
        self.codec_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.rope_deltas = None
        self.post_init()

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = value

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        thinker_reply_part=None,
        inputs_embeds=None,
        use_cache=None,
        input_text_ids=None,
        image_grid_thw=None,
        video_grid_thw=None,
        use_audio_in_video=False,
        audio_feature_lengths=None,
        video_second_per_grid=None,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.model.token_embedding(input_ids) + thinker_reply_part[:, :1]
            if thinker_reply_part.size(1) > 1:
                thinker_reply_part = thinker_reply_part[:, 1:]
        if position_ids is None and attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1).sub(1).masked_fill(attention_mask == 0, 1)
            position_ids = position_ids[:, -inputs_embeds.size(1) :]
        hidden = self.model(
            inputs_embeds=self.thinker_to_talker_proj(inputs_embeds),
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=use_cache,
            cache=cache,
            return_dict=True,
            **kwargs,
        )
        return Qwen2_5OmniTalkerCausalLMOutputWithPast(
            logits=self.codec_head(hidden.last_hidden_state),
            cache=hidden.cache,
            hidden_states=hidden.hidden_states,
            attentions=hidden.attentions,
            thinker_reply_part=thinker_reply_part,
        )

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, **kwargs):
        model_kwargs = super()._update_model_kwargs_for_generation(outputs, model_kwargs, **kwargs)
        model_kwargs["thinker_reply_part"] = outputs.thinker_reply_part
        return model_kwargs
