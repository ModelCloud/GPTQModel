# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.vision_patches import merge_square_patches

from ...runtime import GenerationMixin, MultimodalBaseModelOutputWithPast, MultimodalCausalLMOutputWithPast
from ..clip.modeling_clip import CLIPMLP, CLIPAttn
from ..deepseek_vl.modeling_deepseek_vl import ImageTokenDecoder
from ..idefics2.modeling_idefics2 import (
    Idefics2Encoder,
    Idefics2EncoderLayer,
    Idefics2ForConditionalGeneration,
    Idefics2Model,
    Idefics2ModelBase,
    Idefics2VisionEmbeddings,
    Idefics2VisionTransformer,
)
from .configuration_smolvlm import SmolVLMConfig, SmolVLMVisionConfig


class SmolVLMBaseModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


class SmolVLMCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class SmolVLMModelBase(Idefics2ModelBase):
    config_class = SmolVLMConfig


class SmolVLMVisionEmbeddings(Idefics2VisionEmbeddings):
    pass


class SmolVLMVisionAttn(CLIPAttn):
    is_causal = False


class SmolVLMVisionMLP(CLIPMLP):
    pass


class SmolVLMEncoderLayer(Idefics2EncoderLayer):
    def __init__(self,config):
        nn.Module.__init__(self)
        self.self_attn=SmolVLMVisionAttn(config)
        self.input_layernorm=nn.LayerNorm(config.hidden_size,eps=config.layer_norm_eps)
        self.mlp=SmolVLMVisionMLP(config)
        self.post_attn_layernorm=nn.LayerNorm(config.hidden_size,eps=config.layer_norm_eps)


class SmolVLMEncoder(Idefics2Encoder):
    def __init__(self,config):
        nn.Module.__init__(self)
        self.layers=nn.ModuleList(SmolVLMEncoderLayer(config) for _ in range(config.layers_hidden))


class SmolVLMVisionTransformer(Idefics2VisionTransformer):
    embeddings_type=SmolVLMVisionEmbeddings
    encoder_type=SmolVLMEncoder
    _can_record_outputs={"hidden_states":SmolVLMEncoderLayer,"attentions":SmolVLMVisionAttn}
    no_split_modules=["SmolVLMEncoderLayer"]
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
        return merge_square_patches(features, scale_factor)

    def forward(self, image_hidden_states):
        return self.modality_projection(self.pixel_shuffle(image_hidden_states, self.scale_factor))


class SmolVLMModel(Idefics2Model, SmolVLMModelBase):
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


class SmolVLMForConditionalGeneration(Idefics2ForConditionalGeneration, SmolVLMModelBase, GenerationMixin):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = SmolVLMConfig
    decoder_type = SmolVLMModel
    output_type = SmolVLMCausalLMOutputWithPast


__all__ = ["SmolVLMModel", "SmolVLMModelBase", "SmolVLMVisionTransformer", "SmolVLMForConditionalGeneration"]
