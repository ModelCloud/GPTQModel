# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import Objective

from ..depth_anything.modeling import DinoV2Attn, DinoV2Embeddings
from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import CLIPMLP, CLIPAttn, CLIPEncoder, CLIPEncoderLayer
from ..runtime import ImageClassifierOutput, can_return_tuple, capture_outputs
from ..runtime import initialization as init
from .checkpoint import normalize_checkpoint_state
from .configuration import ViTConfig


class ViTAttn(DinoV2Attn):
    def __init__(self, config):
        super().__init__(config, qkv_bias=config.qkv_bias)


class ViTLayer(CLIPEncoderLayer):
    attn_class = ViTAttn

    def forward(self, hidden_states, attention_mask=None, use_cache=False):
        return super().forward(hidden_states, attention_mask)


class ViTEncoder(CLIPEncoder):
    layer_class = ViTLayer


class ManualViTAttn(CLIPAttn):
    def __init__(self, config):
        super().__init__(config)
        self.attn_dropout = nn.Dropout(self.dropout)
        self.hidden_dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        shape = (*hidden_states.shape[:2], self.attn_heads, self.head_dim)
        query = self.q(hidden_states).view(shape).transpose(1, 2)
        key = self.k(hidden_states).view(shape).transpose(1, 2)
        value = self.v(hidden_states).view(shape).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            scores = scores + attention_mask
        weights = self.attn_dropout(scores.softmax(dim=-1))
        context = torch.matmul(weights, value).transpose(1, 2).contiguous().view_as(hidden_states)
        return self.hidden_dropout(self.out(context)), weights


class ManualViTMLP(CLIPMLP):
    def __init__(self, config):
        super().__init__(config)
        self.hidden_dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states):
        return self.hidden_dropout(super().forward(hidden_states))


class ManualViTEncoderLayer(CLIPEncoderLayer):
    attn_class = ManualViTAttn

    def __init__(self, config):
        super().__init__(config)
        self.mlp = ManualViTMLP(config)


class ManualViTEncoder(CLIPEncoder):
    layer_class = ManualViTEncoderLayer


class ViTBackbone(nn.Module):
    embedder_class = DinoV2Embeddings
    encoder_class = ViTEncoder

    def __init__(self, config):
        super().__init__()
        self.embedder = self.embedder_class(config)
        self.encoder = self.encoder_class(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, pixels, bool_masked_pos=None, **kwargs):
        tokens = self.embedder(pixels) if bool_masked_pos is None else self.embedder(pixels, bool_masked_pos)
        encoded = self.encoder(tokens, **kwargs)
        return self.final_layernorm(encoded.last_hidden_state)


class ManualViTBackbone(ViTBackbone):
    encoder_class = ManualViTEncoder


class ViTModelBase(TypedModelBase):
    backbone_class = ViTBackbone
    config_class = ViTConfig
    base_model_prefix = "vit"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = SDPA
    no_split_modules = ["ViTLayer"]
    _can_record_outputs = {"attentions": ViTAttn, "hidden_states": ViTLayer}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.vit = self.backbone_class(config)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DinoV2Embeddings):
            init.trunc_normal_(module.class_embedding, std=self.config.initializer_range)
            init.trunc_normal_(module.position_embedding, std=self.config.initializer_range)

    def get_input_embeddings(self):
        return None


class ViTForImageClassification(ViTModelBase):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, labels=None, interpolate_pos_encoding=False, **kwargs):
        if labels is not None:
            raise NotImplementedError("ViT supports classifier inference only")
        if pixel_values.ndim != 4 or pixel_values.shape[1] != self.config.channels:
            raise ValueError("ViT requires batched channel-first pixels")
        if not interpolate_pos_encoding and pixel_values.shape[-2:] != (self.config.image_size,) * 2:
            raise ValueError("ViT requires the configured image size or interpolate_pos_encoding=True")
        features = self.vit(pixel_values)
        return ImageClassifierOutput(logits=self.classifier(features[:, 0]))
