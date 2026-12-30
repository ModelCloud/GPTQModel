# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import CLIPMLP, CLIPEncoderLayer, CLIPTextModel
from ..runtime import ModelOutput
from .checkpoint import normalize_checkpoint_state
from .configuration import GroupViTConfig


class Mixer(nn.Module):
    def __init__(self, width, mid, out):
        super().__init__()
        self.up = nn.Linear(width, mid)
        self.down = nn.Linear(mid, out)

    def forward(self, x):
        return self.down(F.gelu(self.up(x.transpose(1, 2)))).transpose(1, 2)


class Cross(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        d = c.hidden_size
        self.attn_heads = heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.eps = c.assign_eps

    def forward(self, groups, patches, hard=False):
        def heads(x):
            return x.unflatten(-1, (self.attn_heads, -1)).transpose(1, 2)

        q, k, v = heads(self.q(groups)), heads(self.k(patches)), heads(self.v(patches))
        scores = (q * q.size(-1) ** -0.5) @ k.transpose(-1, -2)
        if hard:
            weights = torch.zeros_like(scores).scatter_(-2, scores.argmax(-2, keepdim=True), 1.0)
            weights = weights / (weights.sum(-1, keepdim=True) + self.eps)
        else:
            weights = scores.softmax(-1)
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
        self.assign = Cross(c, 1)
        self.norm_new_x = norm(c)
        self.mlp_channels = CLIPMLP(c)

    def forward(self, x, g):
        x = self.norm_x(x)
        base = self.norm_post_tokens(self.mlp_inter(self.norm_tokens(g)))
        refined = self.pre_assign_attn(base, x)
        new = refined + self.assign(refined, x, hard=True)
        return new + self.mlp_channels(self.norm_new_x(new))


class Stage(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.layers = nn.ModuleList(CLIPEncoderLayer(c) for _ in range(c.depths[index]))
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

    def forward(self, x, previous=None):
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
        return self.downsample(x[:, :count], g), g


class Vision(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.patch = nn.Conv2d(c.num_channels, c.hidden_size, c.patch_size, stride=c.patch_size)
        self.input_layernorm = norm(c)
        self.position = nn.Parameter(torch.zeros(1, (c.image_size // c.patch_size) ** 2, c.hidden_size))
        self.stages = nn.ModuleList(Stage(c, i) for i in range(3))
        self.final_layernorm = norm(c)

    def forward(self, pixels):
        x = self.input_layernorm(self.patch(pixels).flatten(2).transpose(1, 2)) + self.position
        g = None
        for stage in self.stages:
            x, g = stage(x, g)
        return self.final_layernorm(x).mean(1)


@dataclass
class GroupViTOutput(ModelOutput):
    logits_per_image: torch.Tensor | None = None
    logits_per_text: torch.Tensor | None = None
    image_embeds: torch.Tensor | None = None
    text_embeds: torch.Tensor | None = None


class GroupViTModel(TypedModelBase):
    config_class = GroupViTConfig
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = Vision(config.vision_config)
        self.text_model = CLIPTextModel(config.text_config)
        h = config.projection_intermediate_dim

        def project(width):
            return nn.Sequential(
                nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, config.projection_dim)
            )

        self.visual_projection = project(config.vision_config.hidden_size)
        self.text_projection = project(config.text_config.hidden_size)
        self.logit_scale = nn.Parameter(torch.tensor(config.logit_scale_init_value))
        self.post_init()

    def forward(self, pixel_values, input_ids=None, attention_mask=None):
        image = F.normalize(self.visual_projection(self.vision_model(pixel_values)), dim=-1)
        if input_ids is None:
            return GroupViTOutput(image_embeds=image)
        text = F.normalize(
            self.text_projection(self.text_model(input_ids, attention_mask=attention_mask).pooler_output), dim=-1
        )
        logits = (text @ image.T) * self.logit_scale.exp()
        return GroupViTOutput(logits.T, logits, image, text)

    def get_input_embeddings(self):
        return self.text_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.text_model.set_input_embeddings(value)
