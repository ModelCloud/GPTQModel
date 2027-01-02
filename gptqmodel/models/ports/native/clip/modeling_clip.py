# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CLIP dual encoder, projection heads and image classifier."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.utils import _pair

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import eager_attn as eager_attn_forward
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import Objective

from ...runtime import (
    BaseModelOutput,
    BaseModelOutputWithPooling,
    GradientCheckpointingLayer,
    ImageClassifierOutput,
    ModelOutput,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
)
from ...runtime import initialization as init
from ..auto import NativeModelBase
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
    _init_target_attrs = ("patch_embedding.weight", "position_embedding.weight")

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
            config.channels, self.embed_dim, self.patch_size, stride=self.patch_size, bias=False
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
    _init_target_attrs = ("token_embedding.weight", "position_embedding.weight")

    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings)[None], persistent=False)

    def rebuild_non_persistent_buffers(self):
        return {
            "position_ids": torch.arange(self.position_embedding.num_embeddings)[None],
        }

    def forward(self, input_ids=None, position_ids=None, inputs_embeds=None):
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        length = inputs_embeds.shape[-2]
        if length > self.position_embedding.num_embeddings:
            raise ValueError("Input exceeds the number of learned positions.")
        if position_ids is None:
            position_ids = self.position_ids[:, :length]
        return inputs_embeds + self.position_embedding(position_ids)


class CLIPAttn(nn.Module):
    def __init__(self, config, *, qkv_bias=True):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.attn_heads = config.attn_heads
        self.head_dim = self.embed_dim // self.attn_heads
        if self.head_dim * self.attn_heads != self.embed_dim:
            raise ValueError("CLIP hidden_size must be divisible by num_attention_heads.")
        self.scale = self.head_dim ** -0.5
        self.dropout = config.attention_dropout
        self.k = nn.Linear(self.embed_dim, self.embed_dim, bias=qkv_bias)
        self.v = nn.Linear(self.embed_dim, self.embed_dim, bias=qkv_bias)
        self.q = nn.Linear(self.embed_dim, self.embed_dim, bias=qkv_bias)
        self.out = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        shape = (*hidden_states.shape[:2], self.attn_heads, self.head_dim)
        query = self.q(hidden_states).reshape(shape).transpose(1, 2)
        key = self.k(hidden_states).reshape(shape).transpose(1, 2)
        value = self.v(hidden_states).reshape(shape).transpose(1, 2)
        attend = self.config.attention_plan.kernel or eager_attn_forward
        attended, weights = attend(
            self, query, key, value, attention_mask, scaling=self.scale,
            dropout=self.dropout if self.training else 0.0, **kwargs,
        )
        return self.out(attended.reshape_as(hidden_states)), weights


class CLIPMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.activation_fn = ACT2FN[config.hidden_act]
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states):
        return self.down(self.activation_fn(self.up(hidden_states)))


class CLIPEncoderLayer(GradientCheckpointingLayer):
    attn_class = CLIPAttn

    def __init__(self, config):
        super().__init__()
        self.self_attn = self.attn_class(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = CLIPMLP(config)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states, attention_mask, **kwargs):
        attn, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask, **kwargs)
        hidden_states = hidden_states + attn
        return hidden_states + self.mlp(self.post_attn_layernorm(hidden_states))


class CLIPEncoder(nn.Module):
    layer_class = CLIPEncoderLayer

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(self.layer_class(config) for _ in range(config.layers_hidden))

    def forward(self, inputs_embeds, attention_mask=None, **kwargs):
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden, attention_mask, **kwargs)
        return BaseModelOutput(last_hidden_state=hidden)


class CLIPModelBase(NativeModelBase):
    config_class = CLIPConfig
    base_model_prefix = "clip"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    attn_features = SDPA_FLEX | FLASH
    no_split_modules = ["CLIPEncoderLayer", "CLIPVisionEmbeddings", "CLIPTextEmbeddings"]
    _can_record_outputs = {"hidden_states": CLIPEncoderLayer, "attentions": CLIPAttn}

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
        elif isinstance(module, (CLIPAttn, CLIPMLP)):
            config = module.config
            residual_std = (2 * config.layers_hidden * config.hidden_size) ** -0.5 * factor
            if isinstance(module, CLIPAttn):
                for linear in (module.q, module.k, module.v):
                    init.normal_(linear.weight, std=residual_std)
                init.normal_(module.out.weight, std=config.hidden_size ** -0.5 * factor)
            else:
                init.normal_(module.up.weight, std=(2 * config.hidden_size) ** -0.5 * factor)
                init.normal_(module.down.weight, std=residual_std)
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


class CLIPTextModel(CLIPModelBase):
    config_class = CLIPTextConfig
    encoder_class = CLIPEncoder
    input_modalities = ("text",)
    _input_embed_layer = "token_embedding"

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = CLIPTextEmbeddings(config)
        self.encoder = self.encoder_class(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.eos_token_id = config.eos_token_id
        self.post_init()

    def _pool_indices(self, ids):
        if self.eos_token_id == 2:
            return ids.int().argmax(-1)
        return (ids == self.eos_token_id).int().argmax(-1)

    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, **kwargs):
        if input_ids is None:
            raise ValueError("CLIP text encoding requires input_ids.")
        ids = input_ids.reshape(-1, input_ids.shape[-1])
        embedded = self.embeddings(ids, position_ids)
        mask = create_causal_mask(self.config, embedded, attention_mask, cache=None)
        encoded = self.encoder(embedded, mask, is_causal=True, **kwargs)
        hidden = self.final_layernorm(encoded.last_hidden_state)
        indices = self._pool_indices(ids)
        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), indices]
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=pooled)


class CLIPVisionModel(CLIPModelBase):
    config_class = CLIPVisionConfig
    input_modalities = ("image",)
    main_input_name = "pixel_values"
    _input_embed_layer = "patch_embedding"

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = CLIPVisionEmbeddings(config)
        self.pre_layrnorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.encoder = CLIPEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    @capture_outputs
    def forward(self, pixel_values=None, interpolate_pos_encoding=False, **kwargs):
        if pixel_values is None:
            raise ValueError("CLIP vision encoding requires pixel_values.")
        embedded = self.embeddings(pixel_values, interpolate_pos_encoding)
        hidden = self.encoder(self.pre_layrnorm(embedded), is_causal=False, **kwargs).last_hidden_state
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=self.final_layernorm(hidden[:, 0]))


class CLIPTextModelWithProjection(CLIPModelBase):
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


class CLIPVisionModelWithProjection(CLIPModelBase):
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


class CLIPModel(CLIPModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("interpolate_pos_encoding",))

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


class CLIPForImageClassification(CLIPModelBase):
    objective = Objective.IMAGE_CLASSIFICATION
    main_input_name = "pixel_values"
    input_modalities = ("image",)

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.labels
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
    "CLIPModel", "CLIPModelBase", "CLIPTextModel", "CLIPTextModelWithProjection",
    "CLIPVisionModel", "CLIPVisionModelWithProjection", "CLIPForImageClassification",
]
