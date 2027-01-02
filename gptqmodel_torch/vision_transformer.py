# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Patch transformer shared by Prismatic, C-RADIO and legacy MiniCPM-V."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .vision_layers import AttnPoolLatent, Mlp, PatchEmbed, resample_abs_pos_embed


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class Scale(nn.Module):
    def __init__(self, width, initial, key):
        super().__init__()
        self.key = key
        self.register_parameter(key, nn.Parameter(torch.full((width,), initial)))

    def forward(self, x):
        return x * getattr(self, self.key)


class Attn(nn.Module):
    def __init__(self, width, heads, bias):
        super().__init__()
        if width % heads:
            raise ValueError("Vision width must be divisible by the head count")
        self.attn_heads = heads
        # Released image checkpoints store the projection under the literal key qkv.
        self.add_module("qkv", nn.Linear(width, 3 * width, bias=bias))
        self.proj = nn.Linear(width, width)
        self.fused_attn = True

    @property
    def fused_qkv(self):
        return self.get_submodule("qkv")

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.fused_qkv(x).view(batch, length, 3, self.attn_heads, -1).permute(2, 0, 3, 1, 4).unbind()
        if self.fused_attn:
            y = F.scaled_dot_product_attention(q, k, v)
        else:
            scores = (q * q.size(-1) ** -0.5) @ k.transpose(-1, -2)
            y = scores.softmax(-1) @ v
        return self.proj(y.transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, width, heads, bias, norm, ratio, activation, scale):
        super().__init__()
        self.norm1 = norm(width)
        self.attn = Attn(width, heads, bias)
        self.ls1 = scale()
        self.norm2 = norm(width)
        self.mlp = Mlp(width, int(width * ratio), act_layer=activation)
        self.ls2 = scale()

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class VisionTransformer(nn.Module):
    supports_activation_checkpointing = False
    exposes_intermediate_features = True

    def __init__(self, *, img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12,
                 mlp_ratio=4., qkv_bias=True, num_classes=0, global_pool="token", in_chans=3,
                 class_token=True, reg_tokens=0, no_embed_class=False, pre_norm=False, eps=1e-6,
                 init_values=None, scale_key="gamma", act_layer=None, dynamic_img_pad=False,
                 dynamic_img_size=False, fc_norm=None, final_norm=True, pool_include_prefix=False):
        super().__init__()
        self.embed_dim = self.num_features = embed_dim
        self.num_prefix_tokens = int(class_token) + reg_tokens
        self.no_embed_class = no_embed_class
        self.grad_checkpointing = False
        if global_pool not in ("", "token", "map", "avg", "max", "avgmax"):
            raise ValueError(f"Unsupported global_pool {global_pool!r}")
        if global_pool == "token" and not class_token:
            raise ValueError("Token pooling requires a class token")
        self.global_pool = global_pool
        self.pool_include_prefix = pool_include_prefix
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim, bias=not pre_norm,
                                      strict_img_size=not dynamic_img_size, dynamic_img_pad=dynamic_img_pad)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if class_token else None
        self.reg_token = nn.Parameter(torch.zeros(1, reg_tokens, embed_dim)) if reg_tokens else None
        positions = self.patch_embed.num_patches + (0 if no_embed_class else self.num_prefix_tokens)
        self.pos_embed = nn.Parameter(torch.empty(1, positions, embed_dim))
        nn.init.normal_(self.pos_embed, std=.02)
        norm = partial(nn.LayerNorm, eps=eps)
        self.norm_pre = norm(embed_dim) if pre_norm else nn.Identity()
        scale = nn.Identity if init_values is None else partial(Scale, embed_dim, init_values, scale_key)
        activation = {None: nn.GELU, "quick_gelu": QuickGELU}[act_layer]
        self.blocks = nn.Sequential(*(Block(embed_dim, num_heads, qkv_bias, norm, mlp_ratio, activation, scale)
                                      for _ in range(depth)))
        # Reduction checkpoints store the final normalization after pooling.
        if fc_norm is None:
            fc_norm = global_pool in ("avg", "max", "avgmax")
        self.norm = norm(embed_dim) if final_norm and not fc_norm else nn.Identity()
        self.fc_norm = norm(embed_dim) if final_norm and fc_norm else nn.Identity()
        self.attn_pool = (AttnPoolLatent(embed_dim, attn_heads=num_heads, mlp_ratio=mlp_ratio, norm_layer=norm)
                          if global_pool == "map" else None)
        self.head = nn.Linear(embed_dim, num_classes) if num_classes else nn.Identity()

    def patch_grid(self, pixels):
        return tuple((s + p - 1) // p if self.patch_embed.dynamic_img_pad else s // p
                     for s, p in zip(pixels.shape[-2:], self.patch_embed.patch_size))

    def tokens(self, pixels):
        x = self.patch_embed(pixels)
        pos = self.pos_embed
        grid = self.patch_grid(pixels)
        if grid != self.patch_embed.grid_size:
            pos = resample_abs_pos_embed(pos, grid, old_size=self.patch_embed.grid_size,
                                         num_prefix_tokens=0 if self.no_embed_class else self.num_prefix_tokens)
        if self.no_embed_class:
            x = x + pos
        prefix = [t.expand(len(x), -1, -1) for t in (self.cls_token, self.reg_token) if t is not None]
        if prefix:
            x = torch.cat([*prefix, x], dim=1)
        return self.norm_pre(x if self.no_embed_class else x + pos)

    def forward_features(self, pixels):
        return self.norm(self.blocks(self.tokens(pixels)))

    def forward_intermediates(self, x, indices=None):
        h, w = self.patch_grid(x)
        if indices is None:
            indices = range(len(self.blocks))
        elif isinstance(indices, int):
            indices = range(len(self.blocks) - indices, len(self.blocks))
        selected = {i if i >= 0 else len(self.blocks) + i for i in indices}
        outputs = []
        x = self.tokens(x)
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in selected:
                patches = x[:, self.num_prefix_tokens:].transpose(1, 2)
                outputs.append(patches.reshape(len(x), self.embed_dim, h, w))
        return self.norm(x), outputs

    def penultimate_patches(self, pixels):
        x = self.tokens(pixels)
        for i in range(len(self.blocks) - 1):
            x = self.blocks[i](x)
        return x[:, self.num_prefix_tokens:]

    def forward_head(self, features, pre_logits=False):
        if not self.global_pool:
            pooled = features
        elif self.global_pool == "token":
            pooled = features[:, 0]
        else:
            patches = features if self.pool_include_prefix else features[:, self.num_prefix_tokens:]
            if self.global_pool == "map":
                pooled = self.attn_pool(patches)
            elif self.global_pool == "max":
                pooled = patches.amax(1)
            elif self.global_pool == "avgmax":
                pooled = (patches.amax(1) + patches.mean(1)) * 0.5
            else:
                pooled = patches.mean(1)
        pooled = self.fc_norm(pooled)
        return pooled if pre_logits else self.head(pooled)

    def forward(self, pixels):
        return self.forward_head(self.forward_features(pixels))


_LARGE = {"embed_dim": 1024, "depth": 24, "num_heads": 16}
_SIGLIP = {"embed_dim": 1152, "depth": 27, "num_heads": 16, "mlp_ratio": 4304 / 1152,
               "patch_size": 14, "class_token": False, "global_pool": "map"}
VISION_PRESETS = {
    "vit_large_patch14_clip_224": dict(**_LARGE, patch_size=14, pre_norm=True, eps=1e-5),
    "vit_large_patch14_clip_336": dict(**_LARGE, patch_size=14, pre_norm=True, eps=1e-5, img_size=336),
    "vit_large_patch14_reg4_dinov2": dict(**_LARGE, patch_size=14, no_embed_class=True, reg_tokens=4,
                                          init_values=1., img_size=518),
    "vit_large_patch16_224": _LARGE,
    "vit_so400m_patch14_siglip_224": _SIGLIP,
    "vit_so400m_patch14_siglip_384": dict(**_SIGLIP, img_size=384),
    "vit_tiny_patch16_224": {"embed_dim": 192, "num_heads": 3},
    "vit_small_patch16_224": {"embed_dim": 384, "num_heads": 6},
    "vit_base_patch16_224": {},
}


def vision_transformer(name, **options):
    return VisionTransformer(**(VISION_PRESETS[name.partition(".")[0]] | options))
