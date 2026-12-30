# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..depth_anything.modeling import DinoV2Embeddings
from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import CLIPMLP, CLIPAttn, CLIPEncoder, CLIPEncoderLayer, CLIPOutput
from ..runtime import initialization as init
from ..vit.modeling import ViTBackbone
from .configuration import FlavaConfig


class FlavaAttn(CLIPAttn):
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


class FlavaMLP(CLIPMLP):
    def __init__(self, config):
        super().__init__(config)
        self.hidden_dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states):
        return self.hidden_dropout(super().forward(hidden_states))


class FlavaEncoderLayer(CLIPEncoderLayer):
    attn_class = FlavaAttn

    def __init__(self, config):
        super().__init__(config)
        self.mlp = FlavaMLP(config)


class FlavaEncoder(CLIPEncoder):
    layer_class = FlavaEncoderLayer


class FlavaImageBackbone(ViTBackbone):
    encoder_class = FlavaEncoder


class FlavaTextEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.embeddings = nn.Module()
        self.embeddings.token_embedding = nn.Embedding(config.vocab, width)
        self.embeddings.position_embeddings = nn.Embedding(config.max_position_embeddings, width)
        self.embeddings.token_type_embeddings = nn.Embedding(config.type_vocab_size, width)
        self.embeddings.LayerNorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.embeddings.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.encoder = FlavaEncoder(config)
        self.final_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)

    def forward(self, ids, mask, types):
        e = self.embeddings
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = e.token_embedding(ids) + e.token_type_embeddings(types if types is not None else torch.zeros_like(ids))
        x = e.dropout(e.LayerNorm(x + e.position_embeddings(positions)))
        if mask is not None:
            if mask.shape != ids.shape:
                raise ValueError("FLAVA requires one mask value per text token")
            mask = (1 - mask[:, None, None, :].to(x.dtype)) * torch.finfo(x.dtype).min
        return self.final_layernorm(self.encoder(x, attention_mask=mask).last_hidden_state)


class FlavaModel(TypedModelBase):
    config_class = FlavaConfig
    input_modalities = ("image", "text")
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_flex_attn = False
    _supports_attention_backend = False
    _keys_to_ignore_on_load_unexpected = [
        r"^(?:flava\.)?(image_codebook|mim_head|mmm_text_head|itm_head|mlm_head|mmm_image_head|multimodal_model|image_to_mm_projection|text_to_mm_projection)\.",
        r"^(?:flava\.)?(image_model|text_model)\.pooler\.",
        r"^(?:flava\.)?image_model\.(embeddings|embedder)\.mask_token$",
        r"^(?:flava\.)?text_model\.embeddings\.position_ids$",
    ]

    def __init__(self, config):
        super().__init__(config)
        for subconfig in (config.image_config, config.text_config):
            if subconfig._attn_implementation is None:
                subconfig._attn_implementation = config._attn_implementation
        self.image_model = FlavaImageBackbone(config.image_config)
        self.text_model = FlavaTextEncoder(config.text_config)
        self.image_projection = nn.Linear(config.image_config.hidden_size, config.projection_dim)
        self.text_projection = nn.Linear(config.text_config.hidden_size, config.projection_dim)
        self.logit_scale = nn.Parameter(torch.tensor(float(config.logit_scale_init_value)))
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DinoV2Embeddings):
            std = self.config.image_config.initializer_range
            init.trunc_normal_(module.class_embedding, std=std)
            init.trunc_normal_(module.position_embedding, std=std)

    def get_input_embeddings(self):
        return self.text_model.embeddings.token_embedding

    def forward(self, pixel_values, input_ids, attention_mask=None, token_type_ids=None, **kwargs):
        image = self.image_model(pixel_values)
        text = self.text_model(input_ids, attention_mask, token_type_ids)
        u = F.normalize(self.image_projection(image[:, 0]), dim=-1)
        v = F.normalize(self.text_projection(text[:, 0]), dim=-1)
        logits = (u @ v.T) * self.logit_scale.exp()
        return CLIPOutput(image_embeds=u, text_embeds=v, logits_per_image=logits, logits_per_text=logits.T)
