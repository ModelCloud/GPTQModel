# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Add instruction tokens to the BLIP image query stream."""

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.llama_layers import TwoProjectionMLP

from ..blip2.modeling import (
    Blip2ForConditionalGeneration,
    Blip2QFormerLayer,
    Blip2QFormerModel,
    Blip2VisionModel,
)
from ..runtime import can_return_tuple, capture_outputs, merge_with_config_defaults
from .configuration import (
    InstructBlipConfig,
    InstructBlipQFormerConfig,
    InstructBlipVideoConfig,
    InstructBlipVisionConfig,
)


class InstructBlipVisionModel(Blip2VisionModel):
    config_class = InstructBlipVisionConfig


class InstructBlipQFormerLayer(Blip2QFormerLayer):
    def __init__(self, config, layer_index):
        super().__init__(config, layer_index)
        self.text_mlp = TwoProjectionMLP(config.hidden_size, config.intermediate_size, bias=True, linear=nn.Linear)
        self.text_mlp.act_fn = ACT2FN[config.hidden_act]
        self.text_final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states, image_states, attention_mask=None, image_attention_mask=None,
                *, query_length, **kwargs):
        attended = self.self_attn(hidden_states, attention_mask=attention_mask, **kwargs)
        queries = self._update_queries(attended[:, :query_length], image_states, image_attention_mask, **kwargs)
        if attended.shape[1] == query_length:
            return queries
        text = attended[:, query_length:]
        text = self.text_final_layernorm(text + self.dropout(self.text_mlp(text)))
        return torch.cat((queries, text), dim=1)


class InstructBlipQFormerModel(Blip2QFormerModel):
    config_class = InstructBlipQFormerConfig
    layer_class = InstructBlipQFormerLayer
    _can_record_outputs = {**Blip2QFormerModel._can_record_outputs, "hidden_states": InstructBlipQFormerLayer}

    def __init__(self, config, num_query_tokens):
        super().__init__(config, num_query_tokens)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, encoder_hidden_states, input_ids=None, attention_mask=None, encoder_attention_mask=None,
                **kwargs):
        queries = self.query_tokens.expand(encoder_hidden_states.shape[0], -1, -1)
        hidden_states = queries
        if input_ids is not None:
            input_ids = input_ids.to(self.token_embedding.weight.device)
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            text = self.token_embedding(input_ids) + self.position_embedding(positions)
            hidden_states = torch.cat((queries.to(text), text), dim=1)
            if attention_mask is not None:
                prefix_mask = attention_mask.new_ones(queries.shape[:2])
                attention_mask = torch.cat((prefix_mask, attention_mask), dim=1).to(hidden_states.device)
        hidden_states = self.dropout(self.layernorm(hidden_states.to(self.layernorm.weight)))
        return self._encode(
            hidden_states, encoder_hidden_states, attention_mask, encoder_attention_mask,
            query_length=queries.shape[1], **kwargs,
        )


class InstructBlipForConditionalGeneration(Blip2ForConditionalGeneration):
    config_class = InstructBlipConfig
    vision_class = InstructBlipVisionModel
    qformer_class = InstructBlipQFormerModel
    input_modalities = ("image", "video", "text")
    _no_split_modules = ["BlipVisionLayer", "InstructBlipQFormerLayer", "T5Layer"]

    def _query_options(self, kwargs):
        return {
            "input_ids": kwargs.pop("qformer_input_ids", None),
            "attention_mask": kwargs.pop("qformer_attention_mask", None),
        }

    def get_decoder(self):
        return self.language_model.get_decoder()

    def get_image_features(self, pixel_values, qformer_input_ids=None, qformer_attention_mask=None,
                           interpolate_pos_encoding=False, *, query_options=None, **kwargs):
        if query_options is None:
            query_options = {"input_ids": qformer_input_ids, "attention_mask": qformer_attention_mask}
        return super().get_image_features(pixel_values, interpolate_pos_encoding, query_options=query_options, **kwargs)

    @can_return_tuple
    def get_video_features(
        self, pixel_values, qformer_input_ids=None, qformer_attention_mask=None, interpolate_pos_encoding=False,
        **kwargs,
    ):
        if pixel_values.ndim != 5 or pixel_values.shape[1] == 0:
            raise ValueError("InstructBLIP video pixels must have shape [batch, frames, channels, height, width]")
        batch, frames = pixel_values.shape[:2]
        if qformer_input_ids is not None:
            if qformer_input_ids.shape[0] != batch:
                raise ValueError("InstructBLIP requires one Q-Former prompt per video")
            qformer_input_ids = qformer_input_ids.repeat_interleave(frames, dim=0)
        if qformer_attention_mask is not None:
            if qformer_attention_mask.shape[0] != batch:
                raise ValueError("InstructBLIP requires one Q-Former mask per video")
            qformer_attention_mask = qformer_attention_mask.repeat_interleave(frames, dim=0)
        features = self.get_image_features(
            pixel_values.flatten(0, 1), qformer_input_ids, qformer_attention_mask, interpolate_pos_encoding, **kwargs,
        )
        features.pooler_output = features.pooler_output.reshape(batch, frames * self.config.num_query_tokens, -1)
        return features

    def _visual_features(self, pixel_values, interpolate_pos_encoding, query_options, **kwargs):
        if pixel_values.ndim != 5:
            return super()._visual_features(pixel_values, interpolate_pos_encoding, query_options, **kwargs)
        if self.config.video_token_id is None:
            raise ValueError("InstructBLIP video generation requires a configured video token")
        features = self.get_video_features(
            pixel_values, query_options["input_ids"], query_options["attention_mask"], interpolate_pos_encoding, **kwargs,
        )
        return features, self.config.video_token_id


class InstructBlipVideoForConditionalGeneration(InstructBlipForConditionalGeneration):
    config_class = InstructBlipVideoConfig
