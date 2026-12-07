# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SigLIP 2 uses variable-resolution patch sequences and bidirectional text encoding."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from transformers.utils.generic import can_return_tuple
from transformers.utils.output_capturing import capture_outputs

from ..clip.modeling_clip import eager_attention_forward as eager_attention_forward
from ..siglip.modeling_siglip import (
    SiglipAttention, SiglipEncoder, SiglipEncoderLayer, SiglipForImageClassification, SiglipMLP, SiglipModel,
    SiglipMultiheadAttentionPoolingHead, SiglipOutput, SiglipPreTrainedModel, SiglipTextEmbeddings,
    SiglipTextModel, SiglipTextModelOutput, SiglipVisionModel, SiglipVisionModelOutput,
)
from .configuration_siglip2 import Siglip2Config, Siglip2TextConfig, Siglip2VisionConfig


@dataclass
class Siglip2Output(SiglipOutput):
    pass


@dataclass
class Siglip2VisionOutput(SiglipVisionModelOutput):
    pass


@dataclass
class Siglip2TextOutput(SiglipTextModelOutput):
    pass


class Siglip2VisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.patch_size = config.patch_size
        self.num_patches = config.num_patches
        self.position_embedding_size = math.isqrt(self.num_patches)
        self.patch_embedding = nn.Linear(config.num_channels * self.patch_size**2, self.embed_dim)
        self.position_embedding = nn.Embedding(self.num_patches, self.embed_dim)

    @staticmethod
    def resize_positional_embeddings(positional_embeddings, spatial_shapes, max_length):
        torch._assert((spatial_shapes > 0).all(), "Spatial dimensions must be positive.")
        torch._assert((spatial_shapes.prod(-1) <= max_length).all(), "Patch grid exceeds sequence length.")
        side = positional_embeddings.shape[0]
        shapes = spatial_shapes.to(device=positional_embeddings.device, dtype=torch.float32)[:, None, :]
        offsets = torch.arange(max_length, device=shapes.device, dtype=shapes.dtype)[None, :, None]
        rows = torch.div(offsets, shapes[..., 1:], rounding_mode="floor")
        cols = offsets - rows * shapes[..., 1:]
        coords = torch.cat((rows, cols), -1) * (offsets < shapes.prod(-1, keepdim=True))

        # Antialiased bilinear interpolation uses wider tent kernels for downsampling.
        scale = side / shapes
        centers = (coords + 0.5) * scale - 0.5
        source = torch.arange(side, device=centers.device, dtype=centers.dtype)
        distance = (source - centers.unsqueeze(-1)).abs()
        weights = (1 - distance / scale.clamp_min(1).unsqueeze(-1)).clamp_min(0)
        weights = weights / weights.sum(-1, keepdim=True)
        kernels = weights[:, :, 0, :, None] * weights[:, :, 1, None, :]
        return kernels.flatten(2).to(positional_embeddings.dtype) @ positional_embeddings.flatten(0, 1)

    def forward(self, pixel_values, spatial_shapes):
        embedded = self.patch_embedding(pixel_values.to(self.patch_embedding.weight.dtype))
        grid = self.position_embedding.weight.view(self.position_embedding_size, self.position_embedding_size, -1)
        return embedded + self.resize_positional_embeddings(grid, spatial_shapes, embedded.shape[1])


class Siglip2TextEmbeddings(SiglipTextEmbeddings):
    pass


class Siglip2Attention(SiglipAttention):
    pass


class Siglip2MLP(SiglipMLP):
    pass


class Siglip2EncoderLayer(SiglipEncoderLayer):
    attention_type = Siglip2Attention
    mlp_type = Siglip2MLP


class Siglip2Encoder(SiglipEncoder):
    layer_type = Siglip2EncoderLayer


class Siglip2MultiheadAttentionPoolingHead(SiglipMultiheadAttentionPoolingHead):
    mlp_type = Siglip2MLP


class Siglip2PreTrainedModel(SiglipPreTrainedModel):
    config_class = Siglip2Config
    base_model_prefix = "siglip2"
    _no_split_modules = ["Siglip2EncoderLayer", "Siglip2TextEmbeddings", "Siglip2VisionEmbeddings"]


class Siglip2TextModel(SiglipTextModel, Siglip2PreTrainedModel):
    config_class = Siglip2TextConfig
    embeddings_type = Siglip2TextEmbeddings
    encoder_type = Siglip2Encoder


class Siglip2VisionModel(SiglipVisionModel, Siglip2PreTrainedModel):
    config_class = Siglip2VisionConfig
    embeddings_type = Siglip2VisionEmbeddings
    encoder_type = Siglip2Encoder
    head_type = Siglip2MultiheadAttentionPoolingHead

    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, pixel_attention_mask, spatial_shapes, **kwargs):
        return self._encode_patches(self.embeddings(pixel_values, spatial_shapes), pixel_attention_mask, **kwargs)


class Siglip2Model(SiglipModel, Siglip2PreTrainedModel):
    config_class = Siglip2Config
    text_model_type = Siglip2TextModel
    vision_model_type = Siglip2VisionModel
    output_type = Siglip2Output

    @can_return_tuple
    def get_image_features(self, pixel_values=None, pixel_attention_mask=None, spatial_shapes=None, **kwargs):
        return self.vision_model(pixel_values, pixel_attention_mask, spatial_shapes, return_dict=True, **kwargs)

    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, pixel_attention_mask=None, spatial_shapes=None,
                attention_mask=None, position_ids=None, return_loss=None, **kwargs):
        vision = self.get_image_features(pixel_values, pixel_attention_mask, spatial_shapes, return_dict=True, **kwargs)
        text = self.get_text_features(input_ids, attention_mask, position_ids, return_dict=True, **kwargs)
        return self._score(text, vision, return_loss)


class Siglip2ForImageClassification(SiglipForImageClassification, Siglip2PreTrainedModel):
    config_class = Siglip2Config
    vision_model_type = Siglip2VisionModel

    @can_return_tuple
    def forward(self, pixel_values=None, pixel_attention_mask=None, spatial_shapes=None, labels=None, **kwargs):
        features = self.vision_model(pixel_values, pixel_attention_mask, spatial_shapes, return_dict=True, **kwargs)
        hidden = features.last_hidden_state
        weights = pixel_attention_mask.unsqueeze(-1).to(hidden.dtype)
        return self._classify(features, (hidden * weights).sum(1) / weights.sum(1), labels)


__all__ = ["Siglip2Model", "Siglip2PreTrainedModel", "Siglip2TextModel", "Siglip2VisionModel", "Siglip2ForImageClassification"]
