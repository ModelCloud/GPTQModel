# SPDX-License-Identifier: Apache-2.0
"""SigLIP text and image encoders with sigmoid contrastive training."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ...runtime import (
    BaseModelOutputWithPooling,
    GradientCheckpointingLayer,
    ImageClassifierOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
)
from ...runtime import initialization as init
from ..auto import NativeModelBase
from ..clip.modeling_clip import (
    CLIPMLP,
    CLIPAttn,
    CLIPEncoder,
    CLIPOutput,
    CLIPTextEmbeddings,
    CLIPTextModelOutput,
    CLIPVisionModelOutput,
)
from ..clip.modeling_clip import eager_attn_forward as eager_attn_forward
from .configuration_siglip import SiglipConfig, SiglipTextConfig, SiglipVisionConfig


@dataclass
class SiglipOutput(CLIPOutput):
    pass


@dataclass
class SiglipTextModelOutput(CLIPTextModelOutput):
    pass


@dataclass
class SiglipVisionModelOutput(CLIPVisionModelOutput):
    pass


class SiglipTextEmbeddings(CLIPTextEmbeddings):
    pass


class SiglipVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.patch_size = config.patch_size
        self.image_size = config.image_size
        height, width = (self.image_size, self.image_size) if isinstance(self.image_size, int) else self.image_size
        self.patch_dims = (self.patch_size, self.patch_size) if isinstance(self.patch_size, int) else tuple(self.patch_size)
        self.grid_size = (height // self.patch_dims[0], width // self.patch_dims[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.num_positions = self.num_patches
        self.patch_embedding = nn.Conv2d(
            config.channels, self.embed_dim, self.patch_size, stride=self.patch_size, padding="valid"
        )
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
        self.register_buffer("position_ids", torch.arange(self.num_positions)[None], persistent=False)

    def interpolate_pos_encoding(self, embeddings, height, width):
        target = (height // self.patch_dims[0], width // self.patch_dims[1])
        if not torch.jit.is_tracing() and target == self.grid_size:
            return self.position_embedding(self.position_ids)
        grid = self.position_embedding.weight.reshape(*self.grid_size, -1).permute(2, 0, 1)[None]
        grid = F.interpolate(
            grid, size=target, mode="bicubic", align_corners=False,
        )
        return grid.flatten(2).transpose(1, 2)

    def forward(self, pixel_values, interpolate_pos_encoding=False):
        tokens = self.patch_embedding(pixel_values.to(self.patch_embedding.weight.dtype)).flatten(2).transpose(1, 2)
        if interpolate_pos_encoding:
            return tokens + self.interpolate_pos_encoding(tokens, *pixel_values.shape[-2:])
        height, width = pixel_values.shape[-2:]
        if (height // self.patch_dims[0], width // self.patch_dims[1]) != self.grid_size:
            raise ValueError("A different SigLIP patch grid requires interpolate_pos_encoding=True")
        return tokens + self.position_embedding(self.position_ids)


class SiglipAttn(CLIPAttn):
    is_causal = False


class SiglipMLP(CLIPMLP):
    pass


class SiglipEncoderLayer(GradientCheckpointingLayer):
    attn_class = SiglipAttn
    mlp_type = SiglipMLP

    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = self.attn_class(config)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = self.mlp_type(config)

    def forward(self, hidden_states, attention_mask, **kwargs):
        update, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask, **kwargs)
        hidden_states = hidden_states + update
        return hidden_states + self.mlp(self.post_attn_layernorm(hidden_states))


class SiglipEncoder(CLIPEncoder):
    layer_type = SiglipEncoderLayer

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.layers = nn.ModuleList(self.layer_type(config) for _ in range(config.layers_hidden))


class SiglipMultiheadAttnPoolingHead(nn.Module):
    _init_target_attrs = ("self_attn.in_proj_weight",)
    mlp_type = SiglipMLP

    def __init__(self, config):
        super().__init__()
        self.probe = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.self_attn = nn.MultiheadAttention(config.hidden_size, config.attn_heads, batch_first=True)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = self.mlp_type(config)

    def forward(self, hidden_state, attention_mask=None):
        probe = self.probe.repeat(hidden_state.size(0), 1, 1)
        padding = ~attention_mask.bool() if attention_mask is not None else None
        pooled, _ = self.self_attn(probe, hidden_state, hidden_state, key_padding_mask=padding)
        return (pooled + self.mlp(self.layernorm(pooled)))[:, 0]


class SiglipModelBase(NativeModelBase):
    config_class = SiglipConfig
    base_model_prefix = "siglip"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _no_split_modules = ["SiglipEncoderLayer", "SiglipTextEmbeddings", "SiglipVisionEmbeddings"]
    _can_record_outputs = {"hidden_states": SiglipEncoderLayer, "attentions": SiglipAttn}

    @classmethod
    def _can_set_attn_implementation(cls):
        return True

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (SiglipVisionEmbeddings, SiglipTextEmbeddings)):
            init.copy_(module.position_ids, torch.arange(module.position_ids.shape[1], device=module.position_ids.device)[None])
        if isinstance(module, (SiglipAttn, SiglipMLP)):
            for child in module.children():
                if isinstance(child, nn.Linear):
                    init.xavier_uniform_(child.weight)
                    if isinstance(module, SiglipMLP):
                        init.normal_(child.bias, std=1e-6)
                    else:
                        init.zeros_(child.bias)
        elif isinstance(module, SiglipMultiheadAttnPoolingHead):
            init.xavier_uniform_(module.probe)
            init.xavier_uniform_(module.self_attn.in_proj_weight)
        elif isinstance(module, (nn.Conv2d, nn.Linear)):
            init.lecun_normal_(module.weight)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, std=module.embedding_dim ** -0.5)


class SiglipTextModel(SiglipModelBase):
    config_class = SiglipTextConfig
    input_modalities = ("text",)
    _input_embed_layer = "token_embedding"
    embeddings_type = SiglipTextEmbeddings
    encoder_type = SiglipEncoder

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = self.embeddings_type(config)
        self.encoder = self.encoder_type(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.head = nn.Linear(config.hidden_size, config.projection_size)
        self.post_init()

    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, **kwargs):
        if input_ids is None:
            raise ValueError("SigLIP text encoding requires input_ids.")
        embedded = self.embeddings(input_ids.reshape(-1, input_ids.shape[-1]), position_ids)
        mask = create_bidirectional_mask(self.config, embedded, attention_mask)
        tokens = self.final_layernorm(self.encoder(embedded, mask, **kwargs).last_hidden_state)
        return BaseModelOutputWithPooling(last_hidden_state=tokens, pooler_output=self.head(tokens[:, -1]))


class SiglipVisionModel(SiglipModelBase):
    config_class = SiglipVisionConfig
    input_modalities = ("image",)
    main_input_name = "pixel_values"
    _input_embed_layer = "patch_embedding"
    embeddings_type = SiglipVisionEmbeddings
    encoder_type = SiglipEncoder
    head_type = SiglipMultiheadAttnPoolingHead

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = self.embeddings_type(config)
        self.encoder = self.encoder_type(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.use_head = config.vision_use_head
        if self.use_head:
            self.head = self.head_type(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.patch_embedding

    def _encode_patches(self, embedded, padding, *, use_pooling_head=True, **kwargs):
        mask = create_bidirectional_mask(self.config, embedded, padding)
        hidden = self.final_layernorm(self.encoder(embedded, mask, **kwargs).last_hidden_state)
        pooled = self.head(hidden, padding) if self.use_head and use_pooling_head else None
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=pooled)

    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, interpolate_pos_encoding=False, **kwargs):
        return self._encode_patches(self.embeddings(pixel_values, interpolate_pos_encoding), None, **kwargs)


class SiglipModel(SiglipModelBase):
    def get_input_embeddings(self):
        return self.text_model.embeddings.token_embedding

    text_model_type = SiglipTextModel
    vision_model_type = SiglipVisionModel
    output_type = SiglipOutput

    def __init__(self, config):
        super().__init__(config)
        self.text_model = self.text_model_type(config.text_config)
        self.vision_model = self.vision_model_type(config.vision_config)
        self.logit_scale = nn.Parameter(torch.zeros(1))
        self.logit_bias = nn.Parameter(torch.zeros(1))
        self.post_init()

    @can_return_tuple
    def get_text_features(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
        return self.text_model(input_ids, attention_mask, position_ids, return_dict=True, **kwargs)

    @can_return_tuple
    def get_image_features(self, pixel_values, interpolate_pos_encoding=False, **kwargs):
        return self.vision_model(pixel_values, interpolate_pos_encoding, return_dict=True, **kwargs)

    def _score(self, text, vision, return_loss):
        words = text.pooler_output / text.pooler_output.norm(p=2, dim=-1, keepdim=True)
        images = vision.pooler_output / vision.pooler_output.norm(p=2, dim=-1, keepdim=True)
        scores = (words @ images.to(words.device).T) * self.logit_scale.exp().to(words.device)
        scores = scores + self.logit_bias.to(words.device)
        loss = None
        if return_loss:
            signs = 2 * torch.eye(*scores.shape, device=scores.device, dtype=scores.dtype) - 1
            loss = -F.logsigmoid(scores * signs).sum(-1).mean()
        return self.output_type(loss, scores.T, scores, words, images, text, vision)

    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None,
                return_loss=None, interpolate_pos_encoding=False, **kwargs):
        vision = self.get_image_features(pixel_values, interpolate_pos_encoding, return_dict=True, **kwargs)
        text = self.get_text_features(input_ids, attention_mask, position_ids, return_dict=True, **kwargs)
        return self._score(text, vision, return_loss)


class SiglipForImageClassification(SiglipModelBase):
    vision_model_type = SiglipVisionModel
    main_input_name = "pixel_values"
    input_modalities = ("image",)

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.labels
        self.vision_model = self.vision_model_type(config.vision_config)
        self.classifier = nn.Linear(config.vision_config.hidden_size, self.num_labels) if self.num_labels else nn.Identity()
        self.post_init()

    def _classify(self, features, pooled, labels):
        logits = self.classifier(pooled)
        loss = self.loss_function(labels=labels, pooled_logits=logits, config=self.config) if labels is not None else None
        return ImageClassifierOutput(loss=loss, logits=logits, hidden_states=features.hidden_states, attentions=features.attentions)

    @can_return_tuple
    def forward(self, pixel_values=None, labels=None, interpolate_pos_encoding=False, **kwargs):
        features = self.vision_model(pixel_values, interpolate_pos_encoding, return_dict=True, **kwargs)
        return self._classify(features, features.last_hidden_state.mean(1), labels)


__all__ = ["SiglipModel", "SiglipModelBase", "SiglipTextModel", "SiglipVisionModel", "SiglipForImageClassification"]
