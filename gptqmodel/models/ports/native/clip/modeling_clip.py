# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CLIP dual encoder, projection heads and image classifier."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.utils import _pair
from transformers import initialization as init
from gptqmodel_torch.activations import ACT2FN
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling, ImageClassifierOutput
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import ModelOutput
from transformers.utils.generic import can_return_tuple
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from .configuration_clip import CLIPConfig, CLIPTextConfig, CLIPVisionConfig


@dataclass
class CLIPTextModelOutput(ModelOutput):
    text_embeds: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


@dataclass
class CLIPVisionModelOutput(ModelOutput):
    image_embeds: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


@dataclass
class CLIPOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits_per_image: torch.Tensor | None = None
    logits_per_text: torch.Tensor | None = None
    text_embeds: torch.Tensor | None = None
    image_embeds: torch.Tensor | None = None
    text_model_output: BaseModelOutputWithPooling | None = None
    vision_model_output: BaseModelOutputWithPooling | None = None

    def to_tuple(self):
        return tuple(v.to_tuple() if isinstance(v, ModelOutput) else v for v in self.values())


class CLIPVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.grid_size = tuple(a // b for a, b in zip(_pair(self.image_size), _pair(self.patch_size)))
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.num_positions = 1 + self.num_patches
        self.class_embedding = nn.Parameter(torch.randn(self.embed_dim))
        self.patch_embedding = nn.Conv2d(
            config.num_channels, self.embed_dim, self.patch_size, stride=self.patch_size, bias=False
        )
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
        self.register_buffer("position_ids", torch.arange(self.num_positions)[None], persistent=False)

    def interpolate_pos_encoding(self, embeddings, height, width):
        if not torch.jit.is_tracing() and embeddings.shape[1] == self.num_positions and height == width:
            return self.position_embedding(self.position_ids)
        positions = self.position_embedding.weight
        grid = positions[1:].reshape(*self.grid_size, -1).permute(2, 0, 1)[None]
        ph, pw = _pair(self.patch_size)
        grid = F.interpolate(grid, size=(height // ph, width // pw), mode="bicubic", align_corners=False)
        return torch.cat([positions[:1][None], grid.flatten(2).transpose(1, 2)], dim=1)

    def forward(self, pixel_values, interpolate_pos_encoding=False):
        height, width = pixel_values.shape[-2:]
        if not interpolate_pos_encoding and (height, width) != tuple(_pair(self.image_size)):
            raise ValueError(f"Input size {(height, width)} differs from configured size {self.image_size}.")
        patches = self.patch_embedding(pixel_values.to(self.patch_embedding.weight.dtype))
        tokens = torch.cat([
            self.class_embedding.expand(patches.shape[0], 1, -1),
            patches.flatten(2).transpose(1, 2),
        ], dim=1)
        if interpolate_pos_encoding:
            return tokens + self.interpolate_pos_encoding(tokens, height, width)
        return tokens + self.position_embedding(self.position_ids)


class CLIPTextEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings)[None], persistent=False)

    def forward(self, input_ids=None, position_ids=None, inputs_embeds=None):
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        length = inputs_embeds.shape[-2]
        if length > self.position_embedding.num_embeddings:
            raise ValueError("Input exceeds the number of learned positions.")
        if position_ids is None:
            position_ids = self.position_ids[:, :length]
        return inputs_embeds + self.position_embedding(position_ids)


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    scores = (query @ key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=module.training)
    return (weights @ value).transpose(1, 2).contiguous(), weights


class CLIPAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError("CLIP hidden_size must be divisible by num_attention_heads.")
        self.scale = self.head_dim ** -0.5
        self.dropout = config.attention_dropout
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        shape = (*hidden_states.shape[:2], self.num_heads, self.head_dim)
        query = self.q_proj(hidden_states).reshape(shape).transpose(1, 2)
        key = self.k_proj(hidden_states).reshape(shape).transpose(1, 2)
        value = self.v_proj(hidden_states).reshape(shape).transpose(1, 2)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        attended, weights = attend(
            self, query, key, value, attention_mask, scaling=self.scale,
            dropout=self.dropout if self.training else 0.0, **kwargs,
        )
        return self.out_proj(attended.reshape_as(hidden_states)), weights


class CLIPMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.activation_fn = ACT2FN[config.hidden_act]
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states):
        return self.fc2(self.activation_fn(self.fc1(hidden_states)))


class CLIPEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.self_attn = CLIPAttention(config)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = CLIPMLP(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states, attention_mask, **kwargs):
        attention, _ = self.self_attn(self.layer_norm1(hidden_states), attention_mask, **kwargs)
        hidden_states = hidden_states + attention
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


class CLIPEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(CLIPEncoderLayer(config) for _ in range(config.num_hidden_layers))

    def forward(self, inputs_embeds, attention_mask=None, **kwargs):
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden, attention_mask, **kwargs)
        return BaseModelOutput(last_hidden_state=hidden)


class CLIPPreTrainedModel(NativePreTrainedModel):
    config_class = CLIPConfig
    base_model_prefix = "clip"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _no_split_modules = ["CLIPEncoderLayer", "CLIPVisionEmbeddings", "CLIPTextEmbeddings"]
    _can_record_outputs = {"hidden_states": CLIPEncoderLayer, "attentions": CLIPAttention}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (CLIPTextEmbeddings, CLIPVisionEmbeddings)):
            init.copy_(module.position_ids, torch.arange(module.position_ids.shape[1], device=module.position_ids.device)[None])
        factor = self.config.initializer_factor
        if isinstance(module, CLIPTextEmbeddings):
            for table in (module.token_embedding, module.position_embedding):
                init.normal_(table.weight, std=0.02 * factor)
        elif isinstance(module, CLIPVisionEmbeddings):
            init.normal_(module.class_embedding, std=module.embed_dim ** -0.5 * factor)
            for table in (module.patch_embedding, module.position_embedding):
                init.normal_(table.weight, std=module.config.initializer_range * factor)
        elif isinstance(module, (CLIPAttention, CLIPMLP)):
            config = module.config
            residual_std = (2 * config.num_hidden_layers * config.hidden_size) ** -0.5 * factor
            if isinstance(module, CLIPAttention):
                for linear in (module.q_proj, module.k_proj, module.v_proj):
                    init.normal_(linear.weight, std=residual_std)
                init.normal_(module.out_proj.weight, std=config.hidden_size ** -0.5 * factor)
            else:
                init.normal_(module.fc1.weight, std=(2 * config.hidden_size) ** -0.5 * factor)
                init.normal_(module.fc2.weight, std=residual_std)
        elif isinstance(module, (CLIPModel, CLIPTextModelWithProjection, CLIPVisionModelWithProjection)):
            for name in ("text_projection", "visual_projection"):
                projection = getattr(module, name, None)
                if projection is not None:
                    init.normal_(projection.weight, std=projection.in_features ** -0.5 * factor)
        elif isinstance(module, nn.LayerNorm):
            init.ones_(module.weight)
            init.zeros_(module.bias)
        elif isinstance(module, nn.Linear) and module.bias is not None:
            init.zeros_(module.bias)


class CLIPTextModel(CLIPPreTrainedModel):
    config_class = CLIPTextConfig
    input_modalities = ("text",)
    _input_embed_layer = "token_embedding"

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = CLIPTextEmbeddings(config)
        self.encoder = CLIPEncoder(config)
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.eos_token_id = config.eos_token_id
        self.post_init()

    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, **kwargs):
        if input_ids is None:
            raise ValueError("CLIP text encoding requires input_ids.")
        ids = input_ids.reshape(-1, input_ids.shape[-1])
        embedded = self.embeddings(ids, position_ids)
        mask = create_causal_mask(self.config, embedded, attention_mask, cache=None)
        encoded = self.encoder(embedded, mask, is_causal=True, **kwargs)
        hidden = self.final_layer_norm(encoded.last_hidden_state)
        if self.eos_token_id == 2:
            indices = ids.int().argmax(-1)
        else:
            indices = (ids == self.eos_token_id).int().argmax(-1)
        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), indices]
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=pooled)


class CLIPVisionModel(CLIPPreTrainedModel):
    config_class = CLIPVisionConfig
    input_modalities = ("image",)
    main_input_name = "pixel_values"
    _input_embed_layer = "patch_embedding"

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = CLIPVisionEmbeddings(config)
        self.pre_layrnorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.encoder = CLIPEncoder(config)
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    @capture_outputs
    def forward(self, pixel_values=None, interpolate_pos_encoding=False, **kwargs):
        if pixel_values is None:
            raise ValueError("CLIP vision encoding requires pixel_values.")
        embedded = self.embeddings(pixel_values, interpolate_pos_encoding)
        hidden = self.encoder(self.pre_layrnorm(embedded), is_causal=False, **kwargs).last_hidden_state
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=self.post_layernorm(hidden[:, 0]))


class CLIPTextModelWithProjection(CLIPPreTrainedModel):
    config_class = CLIPTextConfig
    input_modalities = ("text",)
    base_model_prefix = "text_model"

    def __init__(self, config):
        super().__init__(config)
        self.text_model = CLIPTextModel(config)
        self.text_projection = nn.Linear(config.hidden_size, config.projection_dim, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.text_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.text_model.set_input_embeddings(value)

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, **kwargs):
        result = self.text_model(input_ids, attention_mask, position_ids, return_dict=True, **kwargs)
        return CLIPTextModelOutput(
            self.text_projection(result.pooler_output), result.last_hidden_state, result.hidden_states, result.attentions
        )


class CLIPVisionModelWithProjection(CLIPPreTrainedModel):
    config_class = CLIPVisionConfig
    input_modalities = ("image",)
    base_model_prefix = "vision_model"
    main_input_name = "pixel_values"

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = CLIPVisionModel(config)
        self.visual_projection = nn.Linear(config.hidden_size, config.projection_dim, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.vision_model.get_input_embeddings()

    @can_return_tuple
    def forward(self, pixel_values=None, interpolate_pos_encoding=False, **kwargs):
        result = self.vision_model(pixel_values, interpolate_pos_encoding, return_dict=True, **kwargs)
        return CLIPVisionModelOutput(
            self.visual_projection(result.pooler_output), result.last_hidden_state, result.hidden_states, result.attentions
        )


def contrastive_loss(logits):
    return F.cross_entropy(logits, torch.arange(logits.shape[0], device=logits.device))


def image_text_contrastive_loss(logits):
    return (contrastive_loss(logits) + contrastive_loss(logits.T)) / 2


def _get_vector_norm(embeddings):
    return embeddings.square().sum(dim=-1, keepdim=True).sqrt()


class CLIPModel(CLIPPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.projection_dim = config.projection_dim
        self.text_embed_dim = config.text_config.hidden_size
        self.vision_embed_dim = config.vision_config.hidden_size
        self.text_model = CLIPTextModel(config.text_config)
        self.vision_model = CLIPVisionModel(config.vision_config)
        self.visual_projection = nn.Linear(self.vision_embed_dim, self.projection_dim, bias=False)
        self.text_projection = nn.Linear(self.text_embed_dim, self.projection_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(float(config.logit_scale_init_value)))
        self.post_init()

    @can_return_tuple
    def get_text_features(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
        output = self.text_model(input_ids, attention_mask, position_ids, return_dict=True, **kwargs)
        output.pooler_output = self.text_projection(output.pooler_output)
        return output

    @can_return_tuple
    def get_image_features(self, pixel_values, interpolate_pos_encoding=False, **kwargs):
        output = self.vision_model(pixel_values, interpolate_pos_encoding, return_dict=True, **kwargs)
        output.pooler_output = self.visual_projection(output.pooler_output)
        return output

    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None,
                return_loss=None, interpolate_pos_encoding=False, **kwargs):
        vision = self.get_image_features(pixel_values, interpolate_pos_encoding, return_dict=True, **kwargs)
        text = self.get_text_features(input_ids, attention_mask, position_ids, return_dict=True, **kwargs)
        images = vision.pooler_output / _get_vector_norm(vision.pooler_output)
        words = text.pooler_output / _get_vector_norm(text.pooler_output)
        scores = (words @ images.to(words.device).T) * self.logit_scale.exp().to(words.device)
        return CLIPOutput(
            image_text_contrastive_loss(scores) if return_loss else None,
            scores.T, scores, words, images, text, vision,
        )


class CLIPForImageClassification(CLIPPreTrainedModel):
    main_input_name = "pixel_values"
    input_modalities = ("image",)

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.vision_model = CLIPVisionModel(config.vision_config)
        self.classifier = (
            nn.Linear(config.vision_config.hidden_size, self.num_labels) if self.num_labels > 0 else nn.Identity()
        )
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values=None, labels=None, **kwargs):
        result = self.vision_model(pixel_values, return_dict=True, **kwargs)
        logits = self.classifier(result.last_hidden_state[:, 1:].mean(1))
        loss = self.loss_function(labels=labels, pooled_logits=logits, config=self.config) if labels is not None else None
        return ImageClassifierOutput(loss=loss, logits=logits, hidden_states=result.hidden_states, attentions=result.attentions)


__all__ = [
    "CLIPModel", "CLIPPreTrainedModel", "CLIPTextModel", "CLIPTextModelWithProjection",
    "CLIPVisionModel", "CLIPVisionModelWithProjection", "CLIPForImageClassification",
]
