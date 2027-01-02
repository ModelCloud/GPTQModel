# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MobileNetV3 Small with the feature and classifier checkpoint layouts."""

from collections import OrderedDict

from torch import nn
from torch.nn import functional as F


class _Gate(nn.Module):
    def __init__(self, width):
        super().__init__()
        reduced = max(8, ((width // 4 + 4) // 8) * 8)
        self.conv_reduce = nn.Conv2d(width, reduced, 1)
        self.conv_expand = nn.Conv2d(reduced, width, 1)

    def forward(self, x):
        pooled = self.conv_reduce(x.mean((2, 3), keepdim=True))
        return x * F.hardsigmoid(self.conv_expand(F.relu(pooled)))


class _StemBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_dw = nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.se = _Gate(16)
        self.conv_pw = nn.Conv2d(16, 16, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(16)

    def forward(self, x):
        x = self.se(F.relu(self.bn1(self.conv_dw(x))))
        return self.bn2(self.conv_pw(x))


class _InvertedResidual(nn.Module):
    def __init__(self, source, width, target, *, stride=1, kernel=5, gated=True):
        super().__init__()
        self.conv_pw = nn.Conv2d(source, width, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv_dw = nn.Conv2d(width, width, kernel, stride, kernel // 2, groups=width, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.se = _Gate(width) if gated else nn.Identity()
        self.act = nn.Hardswish() if gated else nn.ReLU()
        self.conv_pwl = nn.Conv2d(width, target, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(target)
        self.skip = stride == 1 and source == target

    def forward(self, x):
        y = self.act(self.bn1(self.conv_pw(x)))
        y = self.se(self.act(self.bn2(self.conv_dw(y))))
        y = self.bn3(self.conv_pwl(y))
        return x + y if self.skip else y


class MobileNetV3Small(nn.Module):
    supports_activation_checkpointing = False
    exposes_intermediate_features = False
    num_features = 576

    def __init__(self, *, num_classes=0, in_chans=3):
        super().__init__()
        self.conv_stem = nn.Conv2d(in_chans, 16, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.blocks = nn.Sequential(
            nn.Sequential(_StemBlock()),
            nn.Sequential(
                _InvertedResidual(16, 72, 24, stride=2, kernel=3, gated=False),
                _InvertedResidual(24, 88, 24, kernel=3, gated=False),
            ),
            nn.Sequential(
                _InvertedResidual(24, 96, 40, stride=2),
                _InvertedResidual(40, 240, 40),
                _InvertedResidual(40, 240, 40),
            ),
            nn.Sequential(_InvertedResidual(40, 120, 48), _InvertedResidual(48, 144, 48)),
            nn.Sequential(
                _InvertedResidual(48, 288, 96, stride=2),
                _InvertedResidual(96, 576, 96),
                _InvertedResidual(96, 576, 96),
            ),
            nn.Sequential(nn.Sequential(OrderedDict(
                conv=nn.Conv2d(96, 576, 1, bias=False), bn1=nn.BatchNorm2d(576), act=nn.Hardswish(),
            ))),
        )
        self.conv_head = nn.Conv2d(576, 1024, 1)
        self.classifier = nn.Linear(1024, num_classes) if num_classes else nn.Identity()

    def forward_features(self, x):
        return self.blocks(F.hardswish(self.bn1(self.conv_stem(x))))

    def forward_head(self, x):
        return self.classifier(F.hardswish(self.conv_head(x.mean((2, 3), keepdim=True))).flatten(1))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))
