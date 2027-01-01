# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import EAGER

from ..depth_anything.modeling import DinoV2Embeddings
from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import CLIPOutput
from ..native.roberta.modeling_roberta import RobertaPooler
from ..runtime import BaseModelOutputWithPooling, can_return_tuple
from ..runtime import initialization as init
from ..vit.modeling import ManualViTBackbone, ManualViTEncoder
from .configuration import FlavaConfig, FlavaMultimodalConfig, FlavaTextConfig


class FlavaTextEncoder(TypedModelBase):
    config_class = FlavaTextConfig
    attn_features = EAGER

    def __init__(self, config):
        super().__init__(config)
        width = config.hidden_size
        self.embeddings = nn.Module()
        self.embeddings.token_embedding = nn.Embedding(config.vocab, width)
        self.embeddings.position_embeddings = nn.Embedding(config.max_position_embeddings, width)
        self.embeddings.token_type_embeddings = nn.Embedding(config.type_vocab_size, width)
        self.embeddings.LayerNorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.embeddings.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.encoder = ManualViTEncoder(config)
        self.final_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)

    def forward(self, ids, mask, types, *, normalize=True, position_ids=None):
        e = self.embeddings
        positions = torch.arange(ids.shape[1], device=ids.device) if position_ids is None else position_ids
        x = e.token_embedding(ids) + e.token_type_embeddings(types if types is not None else torch.zeros_like(ids))
        x = e.dropout(e.LayerNorm(x + e.position_embeddings(positions)))
        if mask is not None:
            if mask.shape != ids.shape:
                raise ValueError("FLAVA requires one mask value per text token")
            mask = (1 - mask[:, None, None, :].to(x.dtype)) * torch.finfo(x.dtype).min
        states = self.encoder(x, attention_mask=mask).last_hidden_state
        return self.final_layernorm(states) if normalize else states


class FlavaTextModel(FlavaTextEncoder):
    _keys_to_ignore_on_load_unexpected = [r"^embeddings\.position_ids$"]

    def __init__(self, config):
        super().__init__(config)
        self.pooler = RobertaPooler(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.embeddings.token_embedding = value

    @can_return_tuple
    def forward(self, input_ids, attention_mask=None, token_type_ids=None, position_ids=None, **kwargs):
        states = super().forward(input_ids, attention_mask, token_type_ids, position_ids=position_ids)
        return BaseModelOutputWithPooling(last_hidden_state=states, pooler_output=self.pooler(states))


@dataclass
class FlavaOutput(CLIPOutput):
    multimodal_embeddings: torch.Tensor | None = None
    multimodal_output: BaseModelOutputWithPooling | None = None


class FlavaFusionBase(TypedModelBase):
    config_class = FlavaMultimodalConfig
    attn_features = EAGER
    main_input_name = "hidden_states"

    def __init__(self, config):
        super().__init__(config)
        width = config.hidden_size
        self.encoder = ManualViTEncoder(config)
        self.final_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.pooler = RobertaPooler(config)

    def _encode(self, x, class_embedding, attention_mask):
        if class_embedding is not None:
            x = torch.cat((class_embedding.expand(x.shape[0], -1, -1), x), dim=1)
        mask = None
        if attention_mask is not None:
            if attention_mask.shape != x.shape[:2]:
                raise ValueError("FLAVA requires one mask value per encoded position including any class token")
            mask = (1 - attention_mask[:, None, None, :].to(x.dtype)) * torch.finfo(x.dtype).min
        encoded = self.encoder(x, attention_mask=mask).last_hidden_state
        hidden = self.final_layernorm(encoded)
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden, pooler_output=self.pooler(hidden),
        )


class FlavaMultimodalEncoder(FlavaFusionBase):
    def __init__(self, config):
        super().__init__(config)
        self.class_embedding = nn.Parameter(torch.zeros(1, 1, config.hidden_size)) if config.use_cls_token else None

    def forward(self, image, text, attention_mask):
        if attention_mask is not None:
            prefix = image.shape[1] + int(self.config.use_cls_token)
            attention_mask = F.pad(attention_mask, (prefix, 0), value=1)
        return self._encode(torch.cat((image, text), dim=1), self.class_embedding, attention_mask)


class FlavaMultimodalModel(FlavaFusionBase):
    def __init__(self, config):
        super().__init__(config)
        # Keep the class token independently materializable during calibration.
        self.embedder = nn.Module()
        self.embedder.class_embedding = (
            nn.Parameter(torch.zeros(1, 1, config.hidden_size)) if config.use_cls_token else None
        )
        self.post_init()

    def get_input_embeddings(self):
        return None

    @can_return_tuple
    def forward(self, hidden_states, attention_mask=None, **kwargs):
        return self._encode(hidden_states, self.embedder.class_embedding, attention_mask)


class FlavaModel(TypedModelBase):
    config_class = FlavaConfig
    input_modalities = ("image", "text")
    attn_features = EAGER
    _keys_to_ignore_on_load_unexpected = [
        r"^(?:flava\.)?(image_codebook|mim_head|mmm_text_head|itm_head|mlm_head|mmm_image_head)\.",
        r"^(?:flava\.)?(image_model|text_model)\.pooler\.",
        r"^(?:flava\.)?image_model\.(embeddings|embedder)\.mask_token$",
        r"^(?:flava\.)?text_model\.embeddings\.position_ids$",
    ]

    def __init__(self, config):
        super().__init__(config)
        for subconfig in (config.image_config, config.text_config, config.multimodal_config):
            if subconfig is not None and subconfig.resolved_attn is None:
                subconfig.resolved_attn = config.resolved_attn
        self.image_model = ManualViTBackbone(config.image_config)
        self.text_model = FlavaTextEncoder(config.text_config)
        self.image_projection = nn.Linear(config.image_config.hidden_size, config.projection_dim)
        self.text_projection = nn.Linear(config.text_config.hidden_size, config.projection_dim)
        self.logit_scale = nn.Parameter(torch.tensor(float(config.logit_scale_init_value)))
        if config.has_multimodal_encoder:
            width = config.multimodal_config.hidden_size
            self.image_to_mm_projection = nn.Linear(config.image_config.hidden_size, width)
            self.text_to_mm_projection = nn.Linear(config.text_config.hidden_size, width)
            self.multimodal_model = FlavaMultimodalEncoder(config.multimodal_config)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DinoV2Embeddings):
            std = self.config.image_config.initializer_range
            init.trunc_normal_(module.class_embedding, std=std)
            init.trunc_normal_(module.position_embedding, std=std)

    def get_input_embeddings(self):
        return self.text_model.embeddings.token_embedding

    def forward(self, pixel_values, input_ids, attention_mask=None, token_type_ids=None,
                use_multimodal_encoder=False, **kwargs):
        if use_multimodal_encoder:
            if not self.config.has_multimodal_encoder:
                raise ValueError("This paired-only FLAVA checkpoint has no multimodal encoder")
            if pixel_values.shape[0] != input_ids.shape[0]:
                raise ValueError("FLAVA fusion requires one caption per image")
        image = self.image_model.encoder(self.image_model.embedder(pixel_values)).last_hidden_state
        text = self.text_model(input_ids, attention_mask, token_type_ids, normalize=False)
        # Fusion consumes the blocks' residual streams before the two final norms.
        fusion = None
        if use_multimodal_encoder:
            fusion = self.multimodal_model(
                self.image_to_mm_projection(image), self.text_to_mm_projection(text), attention_mask,
            )
        u = F.normalize(self.image_projection(self.image_model.final_layernorm(image[:, 0])), dim=-1)
        v = F.normalize(self.text_projection(self.text_model.final_layernorm(text[:, 0])), dim=-1)
        logits = (u @ v.T) * self.logit_scale.exp()
        return FlavaOutput(
            image_embeds=u, text_embeds=v, logits_per_image=logits, logits_per_text=logits.T,
            multimodal_embeddings=fusion.last_hidden_state if fusion is not None else None,
            multimodal_output=fusion,
        )
