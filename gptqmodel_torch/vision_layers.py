# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared vision model components with checkpoint-native parameter names."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.utils import _pair
from torch.utils.checkpoint import checkpoint


class DropPath(nn.Module):
    """Per-example stochastic depth, with deterministic residuals at evaluation."""

    def __init__(self, drop_prob=0.):
        super().__init__()
        if not 0 <= drop_prob <= 1:
            raise ValueError("Expected a probability in [0, 1]")
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or not self.drop_prob:
            return x
        keep = 1 - self.drop_prob
        mask = x.new_empty((x.size(0),) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * (mask.div_(keep) if keep else mask)


class SqueezeExcite(nn.Module):
    def __init__(self, channels, rd_ratio=0.25):
        super().__init__()
        reduced = max(8, (int(channels * rd_ratio + 4) // 8) * 8)
        self.fc1 = nn.Conv2d(channels, reduced, 1)
        self.fc2 = nn.Conv2d(reduced, channels, 1)

    def forward(self, x):
        pooled = x.mean((-2, -1), keepdim=True)
        return x * self.fc2(F.relu(self.fc1(pooled))).sigmoid()


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU,
                 norm_layer=None, bias=True, drop=0.):
        super().__init__()
        width = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, width, bias=_pair(bias)[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(_pair(drop)[0])
        self.norm = norm_layer(width) if norm_layer else nn.Identity()
        self.fc2 = nn.Linear(width, out_features or in_features, bias=_pair(bias)[1])
        self.drop2 = nn.Dropout(_pair(drop)[1])

    def forward(self, x):
        hidden = self.drop1(self.act(self.fc1(x)))
        return self.drop2(self.fc2(self.norm(hidden)))


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, norm_layer=None,
                 bias=True, strict_img_size=True, dynamic_img_pad=False, output_fmt=None):
        super().__init__()
        self.img_size = _pair(img_size)
        self.patch_size = _pair(patch_size)
        self.grid_size = tuple(i // p for i, p in zip(self.img_size, self.patch_size))
        self.num_patches = math.prod(self.grid_size)
        self.strict_img_size = strict_img_size
        self.dynamic_img_pad = dynamic_img_pad
        if output_fmt not in (None, "NHWC"):
            raise ValueError(f"Unsupported patch format {output_fmt}")
        self.output_fmt = output_fmt
        self.proj = nn.Conv2d(in_chans, embed_dim, self.patch_size, stride=self.patch_size, bias=bias)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        h, w = x.shape[-2:]
        if self.strict_img_size and (h, w) != self.img_size:
            raise ValueError(f"Expected image size {self.img_size}, got {(h, w)}")
        ph, pw = self.patch_size
        if self.dynamic_img_pad:
            x = F.pad(x, (0, -w % pw, 0, -h % ph))
        elif not self.strict_img_size and (h % ph or w % pw):
            raise ValueError("Image dimensions must be multiples of the patch size")
        x = self.proj(x)
        return self.norm(x.movedim(1, -1) if self.output_fmt else x.flatten(2).transpose(1, 2))


def resample_abs_pos_embed(posemb, new_size, old_size=None, num_prefix_tokens=1,
                           interpolation="bicubic", antialias=True):
    """Interpolate spatial positions only. Preserve class and register tokens exactly."""
    grid = posemb[:, num_prefix_tokens:]
    old_size = old_size or (math.isqrt(grid.shape[1]),) * 2
    if math.prod(old_size) != grid.shape[1]:
        raise ValueError("Position count does not match the source grid")
    if tuple(old_size) == tuple(new_size):
        return posemb
    grid = grid.transpose(1, 2).unflatten(-1, old_size)
    grid = F.interpolate(grid.float(), size=new_size, mode=interpolation, antialias=antialias)
    patches = grid.flatten(2).transpose(1, 2).to(posemb.dtype)
    return torch.cat((posemb[:, :num_prefix_tokens], patches), dim=1)


class PatchDropout(nn.Module):
    def __init__(self, probability, num_prefix_tokens=1):
        super().__init__()
        self.probability = probability
        self.num_prefix_tokens = num_prefix_tokens

    def forward(self, x):
        if not self.training or not self.probability:
            return x
        patches = x[:, self.num_prefix_tokens:]
        batch, length, width = patches.shape
        count = max(1, int(length * (1 - self.probability)))
        indices = torch.randn(batch, length, device=x.device).argsort(dim=-1)[:, :count]
        selected = patches.gather(1, indices.unsqueeze(-1).expand(batch, count, width))
        return torch.cat((x[:, :self.num_prefix_tokens], selected), dim=1)


class AttnPoolLatent(nn.Module):
    """Pool patches with a learned single-query cross-attention head."""

    def __init__(self, in_features, attn_heads=8, mlp_ratio=4., norm_layer=None, qkv_bias=True):
        super().__init__()
        self.attn_heads = attn_heads
        self.latent_dim = in_features
        self.pos_embed = None
        self.latent = nn.Parameter(torch.empty(1, 1, in_features))
        self.q = nn.Linear(in_features, in_features, bias=qkv_bias)
        self.kv = nn.Linear(in_features, 2 * in_features, bias=qkv_bias)
        self.proj = nn.Linear(in_features, in_features)
        self.norm = norm_layer(in_features) if norm_layer else nn.Identity()
        self.mlp = Mlp(in_features, int(in_features * mlp_ratio))
        self.init_weights()

    def init_weights(self):
        nn.init.trunc_normal_(self.latent)
        with torch.no_grad():
            self.latent.mul_(self.latent_dim ** -0.5)

    def forward(self, x, attn_mask=None):
        batch, _, width = x.shape
        def heads(t):
            return t.unflatten(-1, (self.attn_heads, width // self.attn_heads)).transpose(1, 2)

        q = self.q(self.latent.expand(batch, -1, -1))
        k, v = self.kv(x).chunk(2, dim=-1)
        pooled = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), attn_mask=attn_mask)
        output = self.proj(pooled.reshape(batch, 1, width))
        return (output + self.mlp(self.norm(output)))[:, 0]


def checkpoint_seq(functions, x, skip_last=False):
    for index, layer in enumerate(functions):
        if index < len(functions) - int(skip_last):
            x = checkpoint(layer, x, use_reentrant=False)
        else:
            x = layer(x)
    return x
