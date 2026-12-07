# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from math import isqrt

import torch
from torch import nn
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import MultimodalBaseModelOutputWithPast, MultimodalCausalLMOutputWithPast

from ..clip.modeling_clip import CLIPAttention, CLIPMLP
from ..deepseek_vl.modeling_deepseek_vl import ImageTokenDecoder
from ..idefics2.modeling_idefics2 import (
    Idefics2ForConditionalGeneration,
    Idefics2Model,
    Idefics2VisionEmbeddings, Idefics2Encoder, Idefics2EncoderLayer,
    Idefics2PreTrainedModel,
    Idefics2VisionTransformer,
)
from .configuration_smolvlm import SmolVLMConfig, SmolVLMVisionConfig


class SmolVLMBaseModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


class SmolVLMCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class SmolVLMPreTrainedModel(Idefics2PreTrainedModel):
    config_class = SmolVLMConfig


class SmolVLMVisionEmbeddings(Idefics2VisionEmbeddings):
    pass


class SmolVLMVisionAttention(CLIPAttention):
    is_causal = False


class SmolVLMVisionMLP(CLIPMLP):
    pass


class SmolVLMEncoderLayer(Idefics2EncoderLayer):
    def __init__(self,config):
        nn.Module.__init__(self)
        self.self_attn=SmolVLMVisionAttention(config)
        self.layer_norm1=nn.LayerNorm(config.hidden_size,eps=config.layer_norm_eps)
        self.mlp=SmolVLMVisionMLP(config)
        self.layer_norm2=nn.LayerNorm(config.hidden_size,eps=config.layer_norm_eps)


class SmolVLMEncoder(Idefics2Encoder):
    def __init__(self,config):
        nn.Module.__init__(self)
        self.layers=nn.ModuleList(SmolVLMEncoderLayer(config) for _ in range(config.num_hidden_layers))


class SmolVLMVisionTransformer(Idefics2VisionTransformer):
    embeddings_type=SmolVLMVisionEmbeddings
    encoder_type=SmolVLMEncoder
    _can_record_outputs={"hidden_states":SmolVLMEncoderLayer,"attentions":SmolVLMVisionAttention}
    _no_split_modules=["SmolVLMEncoderLayer"]
    config_class = SmolVLMVisionConfig


class SmolVLMSimpleMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = nn.Linear(
            config.vision_config.hidden_size * config.scale_factor**2, config.text_config.hidden_size, bias=False
        )

    def forward(self, x):
        return self.proj(x)


class SmolVLMConnector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.scale_factor = config.scale_factor
        self.modality_projection = SmolVLMSimpleMLP(config)

    def pixel_shuffle(self, features, scale_factor):
        b, n, d = features.shape
        size = isqrt(n)
        side = size // scale_factor
        blocks = features.reshape(b, side, scale_factor, side, scale_factor, d)
        return blocks.transpose(2, 3).reshape(b, side * side, -1)

    def forward(self, image_hidden_states):
        return self.modality_projection(self.pixel_shuffle(image_hidden_states, self.scale_factor))


class SmolVLMModel(Idefics2Model, SmolVLMPreTrainedModel):
    config_class = SmolVLMConfig
    vision_type = SmolVLMVisionTransformer
    connector_type = SmolVLMConnector
    output_type = SmolVLMBaseModelOutputWithPast
    keep_empty_image = True
    get_placeholder_mask = ImageTokenDecoder.get_placeholder_mask

    @staticmethod
    def image_sequence_length(config):
        patches = config.vision_config.image_size // config.vision_config.patch_size
        return (patches // config.scale_factor) ** 2

    def project_patches(self, hidden, patch_mask):
        return self.connector(hidden)

    def inputs_merger(self, input_ids, inputs_embeds, image_hidden_states):
        values = (
            torch.cat(image_hidden_states) if isinstance(image_hidden_states, (list, tuple)) else image_hidden_states
        )
        mask = self.get_placeholder_mask(input_ids, inputs_embeds, values)
        return inputs_embeds.masked_scatter(mask, values.to(inputs_embeds))


class SmolVLMForConditionalGeneration(Idefics2ForConditionalGeneration, SmolVLMPreTrainedModel, GenerationMixin):
    config_class = SmolVLMConfig
    decoder_type = SmolVLMModel
    output_type = SmolVLMCausalLMOutputWithPast


__all__ = ["SmolVLMModel", "SmolVLMPreTrainedModel", "SmolVLMVisionTransformer", "SmolVLMForConditionalGeneration"]
