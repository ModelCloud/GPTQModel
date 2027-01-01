# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import CLIPMLP, CLIPAttn, CLIPEncoder, CLIPEncoderLayer, CLIPTextModel
from ..runtime import BaseModelOutputWithPooling, ModelOutput
from .checkpoint import normalize_checkpoint_state
from .configuration import GroupViTConfig, GroupViTVisionConfig


class GroupViTAttn(CLIPAttn):
    def forward(self, hidden_states, attention_mask=None, **kwargs):
        shape = (*hidden_states.shape[:2], self.attn_heads, self.head_dim)
        query = (self.q(hidden_states) * self.scale).reshape(shape).transpose(1, 2)
        key = self.k(hidden_states).reshape(shape).transpose(1, 2)
        value = self.v(hidden_states).reshape(shape).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-1, -2))
        if attention_mask is not None:
            scores = scores + attention_mask
        weights = F.dropout(scores.softmax(dim=-1), p=self.dropout, training=self.training)
        context = torch.matmul(weights, value).transpose(1, 2).reshape_as(hidden_states)
        return self.out(context), weights


class GroupViTEncoderLayer(CLIPEncoderLayer):
    attn_class = GroupViTAttn


class GroupViTEncoder(CLIPEncoder):
    layer_class = GroupViTEncoderLayer


class GroupViTTextModel(CLIPTextModel):
    encoder_class = GroupViTEncoder
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_flex_attn = False
    _supports_attention_backend = False


class Mixer(nn.Module):
    def __init__(self, width, mid, out):
        super().__init__()
        self.up = nn.Linear(width, mid)
        self.down = nn.Linear(mid, out)

    def forward(self, x):
        return self.down(F.gelu(self.up(x.transpose(1, 2)))).transpose(1, 2)


class Cross(nn.Module):
    def __init__(self, c, heads, *, pre_scale=True):
        super().__init__()
        d = c.hidden_size
        self.attn_heads = heads
        self.scale = (d // heads) ** -0.5 if pre_scale else d ** -0.5
        self.pre_scale = pre_scale
        self.dropout = c.attention_dropout
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.eps = c.assign_eps

    def forward(self, groups, patches, hard=False, routes=None):
        def heads(x):
            return x.unflatten(-1, (self.attn_heads, -1)).transpose(1, 2)

        q, k, v = heads(self.q(groups)), heads(self.k(patches)), heads(self.v(patches))
        if self.pre_scale:
            scores = (q * self.scale) @ k.transpose(-1, -2)
        else:
            scores = (q @ k.transpose(-1, -2)) * self.scale
        if routes is not None:
            routes.append(scores.squeeze(1).softmax(1))
        if hard:
            if self.training:
                gumbel = torch.distributions.gumbel.Gumbel(
                    torch.full((), 0.0, device=scores.device, dtype=scores.dtype),
                    torch.full((), 1.0, device=scores.device, dtype=scores.dtype),
                )
                scores = scores + gumbel.sample(scores.shape)
            probabilities = scores.softmax(dim=-2)
            hard = torch.zeros_like(scores).scatter_(-2, probabilities.max(-2, keepdim=True)[1], 1.0)
            weights = hard - probabilities.detach() + probabilities
            weights = weights / (weights.sum(-1, keepdim=True) + self.eps)
        else:
            weights = F.dropout(scores.softmax(-1), p=self.dropout, training=self.training)
        return self.out((weights @ v).transpose(1, 2).flatten(2))


def norm(c):
    return nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)


class Refine(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn = Cross(c, c.attn_heads)
        self.norm2 = norm(c)
        self.mlp = CLIPMLP(c)
        self.norm_post = norm(c)

    def forward(self, g, x):
        g = g + self.attn(g, x)
        return self.norm_post(g + self.mlp(self.norm2(g)))


class Grouping(nn.Module):
    def __init__(self, c, n):
        super().__init__()
        self.norm_tokens = norm(c)
        self.mlp_inter = Mixer(n, int(c.hidden_size * c.assign_mlp_ratio[0]), n)
        self.norm_post_tokens = norm(c)
        self.norm_x = norm(c)
        self.pre_assign_attn = Refine(c)
        self.assign = Cross(c, 1, pre_scale=False)
        self.norm_new_x = norm(c)
        self.mlp_channels = CLIPMLP(c)

    def forward(self, x, g, routes=None):
        x = self.norm_x(x)
        base = self.norm_post_tokens(self.mlp_inter(self.norm_tokens(g)))
        refined = self.pre_assign_attn(base, x)
        new = refined + self.assign(refined, x, hard=True, routes=routes)
        return new + self.mlp_channels(self.norm_new_x(new))


class Stage(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.layers = nn.ModuleList(GroupViTEncoderLayer(c) for _ in range(c.depths[index]))
        n = c.num_group_tokens[index]
        if n:
            self.group_token = nn.Parameter(torch.zeros(1, n, c.hidden_size))
            self.downsample = Grouping(c, n)
            if index:
                self.group_projector = nn.Sequential(
                    norm(c), Mixer(c.num_group_tokens[index - 1], int(c.hidden_size * c.assign_mlp_ratio[0]), n)
                )
        else:
            self.group_token = None

    def forward(self, x, previous=None, routes=None):
        count = x.shape[1]
        if self.group_token is not None:
            g = self.group_token.expand(x.shape[0], -1, -1)
            if previous is not None:
                g = g + self.group_projector(previous)
            x = torch.cat((x, g), dim=1)
        for layer in self.layers:
            x = layer(x, attention_mask=None)
        if self.group_token is None:
            return x, None
        g = x[:, count:]
        return self.downsample(x[:, :count], g, routes), g


class Vision(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.image_size = c.image_size
        self.patch = nn.Conv2d(c.num_channels, c.hidden_size, c.patch_size, stride=c.patch_size)
        self.input_layernorm = norm(c)
        self.position = nn.Parameter(torch.zeros(1, (c.image_size // c.patch_size) ** 2, c.hidden_size))
        self.stages = nn.ModuleList(Stage(c, i) for i in range(3))
        self.final_layernorm = norm(c)

    def encode(self, pixels, routes=None):
        if pixels.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(f"GroupViT requires image size {self.image_size} x {self.image_size}, got {pixels.shape[-2:]}")
        x = self.input_layernorm(self.patch(pixels).flatten(2).transpose(1, 2)) + self.position
        g = None
        for stage in self.stages:
            x, g = stage(x, g, routes)
        return self.final_layernorm(x)

    def forward(self, pixels, routes=None):
        x = self.encode(pixels, routes)
        return x.mean(1) if routes is None else x


@dataclass
class GroupViTOutput(ModelOutput):
    logits_per_image: torch.Tensor | None = None
    logits_per_text: torch.Tensor | None = None
    image_embeds: torch.Tensor | None = None
    text_embeds: torch.Tensor | None = None
    segmentation_logits: torch.Tensor | None = None


class GroupViTModel(TypedModelBase):
    config_class = GroupViTConfig
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_flex_attn = False
    _supports_attention_backend = False

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = Vision(config.vision_config)
        self.text_model = GroupViTTextModel(config.text_config)
        h = config.projection_intermediate_dim

        def project(width):
            return nn.Sequential(
                nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, config.projection_dim)
            )

        self.visual_projection = project(config.vision_config.hidden_size)
        self.text_projection = project(config.text_config.hidden_size)
        self.logit_scale = nn.Parameter(torch.tensor(config.logit_scale_init_value))
        self.post_init()

    def forward(self, pixel_values, input_ids=None, attention_mask=None, output_segmentation=False):
        if output_segmentation and input_ids is None:
            raise ValueError("Segmentation requires text prompts")
        routes = [] if output_segmentation else None
        tokens = self.vision_model(pixel_values, routes)
        pooled = tokens.mean(1) if output_segmentation else tokens
        image = F.normalize(self.visual_projection(pooled), dim=-1)
        if input_ids is None:
            return GroupViTOutput(image_embeds=image)
        text = F.normalize(
            self.text_projection(self.text_model(input_ids, attention_mask=attention_mask).pooler_output), dim=-1
        )
        logits = (text @ image.T) * self.logit_scale.exp()
        masks = None
        if output_segmentation:
            # Compose soft patch assignments while retaining hard routing for feature updates.
            groups = F.normalize(self.visual_projection(tokens.flatten(0, 1)), dim=-1)
            scale = self.logit_scale.exp()
            scores = (groups @ text.T * scale).view(*tokens.shape[:2], -1)
            patch = self.vision_model.patch.stride
            size = pixel_values.shape[-2:]
            grid = tuple(dim // stride for dim, stride in zip(size, patch))
            weights = (routes[1] @ routes[0]).unflatten(-1, grid)
            weights = F.interpolate(weights, size=size, mode="bilinear", align_corners=False)
            masks = (scores.transpose(1, 2) @ weights.flatten(2)).unflatten(-1, size) * scale
        return GroupViTOutput(logits.T, logits, image, text, masks)

    def get_input_embeddings(self):
        return self.text_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.text_model.set_input_embeddings(value)


class GroupViTVisionModel(TypedModelBase):
    config_class = GroupViTVisionConfig
    main_input_name = "pixel_values"
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    _supports_sdpa = False
    _supports_flash_attn = False
    _supports_flex_attn = False
    _supports_attention_backend = False

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = Vision(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.vision_model.patch

    def forward(self, pixel_values):
        tokens = self.vision_model.encode(pixel_values)
        return BaseModelOutputWithPooling(last_hidden_state=tokens, pooler_output=tokens.mean(1))
