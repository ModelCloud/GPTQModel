# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 3n MobileNetV5 encoder with checkpoint-native parameter names."""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F


class _RMS(nn.Module):
    def __init__(self, channels, activate=False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.activate = activate

    def forward(self, x):
        x = x * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-6)
        x = x * self.weight[:, None, None]
        return F.gelu(x, approximate="tanh") if self.activate else x


class _Downsample(nn.Conv2d):
    def __init__(self, source, target, kernel, *, groups=1, bias=False):
        super().__init__(source, target, kernel, stride=2, groups=groups, bias=bias)

    def forward(self, x):
        # TensorFlow SAME uses asymmetric padding on even input sizes.
        r = self.kernel_size[0] // 2
        return super().forward(F.pad(x, (r - 1 + x.size(3) % 2, r, r - 1 + x.size(2) % 2, r)))


def _conv(source, target, kernel=1, *, depthwise=False, down=False, activate=False, bias=False):
    groups = source if depthwise else 1
    if down:
        op = _Downsample(source, target, kernel, groups=groups, bias=bias)
    else:
        op = nn.Conv2d(source, target, kernel, padding=kernel // 2, groups=groups, bias=bias)
    return nn.Sequential(OrderedDict(conv=op, bn=_RMS(target, activate)))


class _Edge(nn.Module):
    def __init__(self, source, target, down=False):
        super().__init__()
        self.conv_exp = (_Downsample(source, source * 4, 3) if down else
                         nn.Conv2d(source, source * 4, 3, padding=1, bias=False))
        self.bn1 = _RMS(source * 4, True)
        self.conv_pwl = nn.Conv2d(source * 4, target, 1, bias=False)
        self.bn2 = _RMS(target)
        self.skip = not down

    def forward(self, x):
        y = self.bn2(self.conv_pwl(self.bn1(self.conv_exp(x))))
        return x + y if self.skip else y


class _Scale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((width,), 1e-5))

    def forward(self, x):
        return x * self.gamma[:, None, None]


class _Bottleneck(nn.Module):
    def __init__(self, source, target, expansion, kernel=0, *, down=False, scale=True):
        super().__init__()
        hidden = source * expansion
        self.dw_start = _conv(source, source, kernel, depthwise=True) if kernel else nn.Identity()
        self.pw_exp = _conv(source, hidden, activate=True)
        self.dw_mid = _conv(hidden, hidden, 5, depthwise=True, down=True, activate=True) if down else nn.Identity()
        self.pw_proj = _conv(hidden, target)
        self.layer_scale = _Scale(target) if scale else nn.Identity()
        self.skip = source == target and not down

    def forward(self, x):
        y = self.layer_scale(self.pw_proj(self.dw_mid(self.pw_exp(self.dw_start(x)))))
        return x + y if self.skip else y


class _MultiQuery(nn.Module):
    def __init__(self, width, heads, dim, reduce_kv):
        super().__init__()
        self.heads = heads
        self.dim = dim
        self.query = nn.Sequential(OrderedDict(proj=nn.Conv2d(width, heads * dim, 1, bias=False)))
        for name in ("key", "value"):
            route = nn.Sequential()
            if reduce_kv:
                route.add_module("down_conv", _Downsample(width, width, 3, groups=width))
                route.add_module("norm", _RMS(width))
            route.add_module("proj", nn.Conv2d(width, dim, 1, bias=False))
            setattr(self, name, route)
        self.output = nn.Sequential(OrderedDict(proj=nn.Conv2d(heads * dim, width, 1, bias=False)))

    def forward(self, x):
        b, _, h, w = x.shape
        q = self.query(x).reshape(b, self.heads, self.dim, -1).transpose(2, 3).contiguous()
        k = self.key(x).flatten(2).transpose(1, 2).unsqueeze(1).contiguous()
        v = self.value(x).flatten(2).transpose(1, 2).unsqueeze(1).contiguous()
        y = F.scaled_dot_product_attention(q, k, v)
        return self.output(y.transpose(2, 3).reshape(b, -1, h, w).contiguous())


class _Attn(nn.Module):
    def __init__(self, width, heads, dim, reduce_kv):
        super().__init__()
        self.norm = _RMS(width)
        self.attn = _MultiQuery(width, heads, dim, reduce_kv)
        self.layer_scale = _Scale(width)

    def forward(self, x):
        return x + self.layer_scale(self.attn(self.norm(x)))


class _Fusion(nn.Module):
    def __init__(self, width, resolution):
        super().__init__()
        self.ffn = _Bottleneck(width, 2048, 2, scale=False)
        self.norm = _RMS(2048)
        self.resolution = resolution

    def forward(self, fine, coarse):
        h, w = fine.shape[-2:]
        coarse = F.interpolate(coarse, size=(h, w), mode="nearest")
        x = self.ffn(torch.cat((fine, coarse), dim=1))
        size = self.resolution
        if h % size or w % size:
            x = F.interpolate(x, size=(size, size), mode="bilinear")
        elif (h, w) != (size, size):
            x = F.avg_pool2d(x, (h // size, w // size))
        return self.norm(x)


class MobileNetV5Encoder(nn.Module):
    supports_activation_checkpointing = False
    exposes_intermediate_features = False

    num_features = 2048

    def __init__(self, *, channel_multiplier=1., msfa_output_resolution=16, in_chans=3, num_classes=0):
        super().__init__()
        if num_classes or channel_multiplier <= 0 or msfa_output_resolution <= 0:
            raise ValueError("Expected a feature-only MobileNetV5 encoder with positive scale and resolution")

        def width(base):
            value = base * channel_multiplier
            channels = max(8, int(value + 4) // 8 * 8)
            return channels + 8 if channels < value * 0.9 else channels

        stem = max(64, width(64))
        a, b, c, d = map(width, (128, 256, 640, 1280))
        self.conv_stem = _conv(in_chans, stem, 3, down=True, activate=True, bias=True)
        self.blocks = nn.Sequential(
            nn.Sequential(_Edge(stem, a, True), _Edge(a, a), _Edge(a, a)),
            nn.Sequential(_Bottleneck(a, b, 6, 3, down=True),
                          *(_Bottleneck(b, b, 4, k) for k in (5, 3, 5, 3))),
            nn.Sequential(_Bottleneck(b, c, 6, 5, down=True),
                          *(_Bottleneck(c, c, 4, 5) for _ in range(7)), _Bottleneck(c, c, 1)),
            nn.Sequential(_Bottleneck(c, d, 6, 5, down=True)),
        )
        for stage, count, channels, heads, dim in ((2, 14, c, 12, 64), (3, 19, d, 16, 96)):
            for _ in range(count):
                self.blocks[stage].append(_Attn(channels, heads, dim, stage == 2))
                self.blocks[stage].append(_Bottleneck(channels, channels, 2))
        self.msfa = _Fusion(c + d, msfa_output_resolution)

    def forward_features(self, x):
        x = self.blocks[0](self.conv_stem(x))
        fine = self.blocks[2](self.blocks[1](x))
        return self.msfa(fine, self.blocks[3](fine))

    def forward_head(self, x):
        return x

    def forward(self, x):
        return self.forward_features(x)
