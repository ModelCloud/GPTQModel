# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kosmos-2.5 document patches, resampler and cached text decoding."""

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..kosmos2.modeling import (
    Kosmos2ForConditionalGeneration,
    Kosmos2ImageProjection,
    Kosmos2TextLayer,
    Kosmos2TextModel,
)
from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import BartAttn, PreScaledBartAttn
from ..pix2struct.modeling import Pix2StructVisionEncoder, Pix2StructVisionLayer
from ..runtime import BaseModelOutputWithPooling, OutputRecorder, can_return_tuple
from ..t5.modeling import T5Attn
from .configuration import Kosmos25Config, Kosmos25TextConfig, Kosmos25VisionConfig


class Kosmos25VisionLayer(Pix2StructVisionLayer):
    @staticmethod
    def attn_scaling(config):
        return config.attention_head_dim ** -0.5


class Kosmos25VisionEncoder(Pix2StructVisionEncoder):
    config_class = Kosmos25VisionConfig
    layer_class = Kosmos25VisionLayer
    _can_record_outputs = {
        "hidden_states": Kosmos25VisionLayer,
        "attentions": OutputRecorder(T5Attn, index=1, layer_name="self_attn"),
    }


class Kosmos25TextLayer(Kosmos2TextLayer):
    attn_cls = PreScaledBartAttn

    @staticmethod
    def context_layer_norm_eps(config):
        return None


class Kosmos25ImageProjection(Kosmos2ImageProjection):
    attn_cls = PreScaledBartAttn


class Kosmos25TextModel(Kosmos2TextModel):
    config_class = Kosmos25TextConfig
    layer_class = Kosmos25TextLayer
    _can_record_outputs = {
        "hidden_states": Kosmos25TextLayer,
        "attentions": OutputRecorder(BartAttn, index=1, layer_name="self_attn"),
    }

    def _init_embeddings(self, config):
        super()._init_embeddings(config)
        self.segment_embedding = nn.Embedding(2, config.hidden_size)

    def _image_conditioning(self, hidden, image_embeds, image_embeds_position_mask):
        # Delimiters carry -1 in the processor mask and retain their token embeddings.
        if image_embeds_position_mask is not None:
            image_embeds_position_mask = image_embeds_position_mask.eq(1)
        return super()._image_conditioning(hidden, image_embeds, image_embeds_position_mask)

    def _embedding_output(self, hidden, positions, image_embeds_position_mask):
        positions = positions.to(hidden)
        if image_embeds_position_mask is None:
            segments = hidden.new_zeros(hidden.shape[:2], dtype=torch.long)
        else:
            segments = image_embeds_position_mask.ne(0).to(device=hidden.device, dtype=torch.long)
            segments = F.pad(segments, (0, hidden.size(1) - segments.size(1)))
        return hidden * self.embedding_scale + (positions + self.segment_embedding(segments).to(positions))


class Kosmos25ForConditionalGeneration(Kosmos2ForConditionalGeneration):
    image_inputs = EncoderInputTraits("flattened_patches", ("image_attention_mask",))

    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Kosmos25Config
    no_split_modules = ["Kosmos25VisionLayer", "Kosmos25TextLayer"]

    def __init__(self, config):
        TypedModelBase.__init__(self, config)
        config.vision_config.resolved_attn = config.resolved_attn
        config.text_config.resolved_attn = config.resolved_attn
        self.vision_model = Kosmos25VisionEncoder(config.vision_config)
        self.image_to_text_projection = Kosmos25ImageProjection(config)
        self.text_model = Kosmos25TextModel(config.text_config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_image_features(self, flattened_patches, image_attention_mask=None, **kwargs):
        output = self.vision_model(flattened_patches, attention_mask=image_attention_mask, **kwargs)
        image_embeds, _ = self.image_to_text_projection(F.normalize(output.last_hidden_state, dim=-1))
        return BaseModelOutputWithPooling(
            last_hidden_state=output.last_hidden_state, pooler_output=image_embeds,
            hidden_states=output.hidden_states, attentions=output.attentions,
        )

    @can_return_tuple
    def forward(self, input_ids=None, flattened_patches=None, width=None, height=None, attention_mask=None,
                image_attention_mask=None, image_embeds_position_mask=None, cache=None, image_embeds=None,
                inputs_embeds=None, position_ids=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        image_outputs = None
        if flattened_patches is not None:
            if image_embeds is not None:
                raise ValueError("Supply Kosmos-2.5 image patches or projected image embeddings")
            image_outputs = self.get_image_features(flattened_patches, image_attention_mask, **kwargs)
            image_embeds = image_outputs.pooler_output
        output = super().forward(
            input_ids=input_ids, attention_mask=attention_mask, image_embeds_position_mask=image_embeds_position_mask,
            cache=cache, image_embeds=image_embeds, inputs_embeds=inputs_embeds, position_ids=position_ids,
            labels=labels, use_cache=use_cache, logits_to_keep=logits_to_keep, return_dict=True, **kwargs,
        )
        return output if image_outputs is None else replace(output, image_outputs=image_outputs)

    @torch.no_grad()
    def generate(self, inputs=None, *, flattened_patches=None, image_embeds=None, image_attention_mask=None,
                 width=None, height=None, **kwargs):
        if flattened_patches is not None:
            if image_embeds is not None:
                raise ValueError("Supply Kosmos-2.5 image patches or projected image embeddings")
            image_embeds = self.get_image_features(flattened_patches, image_attention_mask).pooler_output
        return super().generate(inputs, image_embeds=image_embeds, **kwargs)
