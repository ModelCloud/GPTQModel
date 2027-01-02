# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-compatible native vision backbones."""

import torch
from torch import nn

from gptqmodel.utils.checkpointing import checkpoint


_RESNETS = {
    "resnet18": (False, (2, 2, 2, 2)),
    "resnet26": (True, (2, 2, 2, 2)),
    "resnet34": (False, (3, 4, 6, 3)),
    "resnet50": (True, (3, 4, 6, 3)),
    "resnet101": (True, (3, 4, 23, 3)),
    "resnet152": (True, (3, 8, 36, 3)),
}


class ResidualVision(nn.Module):
    supports_activation_checkpointing = True
    exposes_intermediate_features = True

    def __init__(self, bottleneck, depths, *, num_classes, channels=(64, 128, 256, 512), in_chans=3,
                 features_only=False, out_indices=(0, 1, 2, 3, 4), global_pool="avg", drop_rate=0.0):
        super().__init__()
        from torchvision.models.resnet import BasicBlock, Bottleneck

        if global_pool not in {"avg", "max", ""}:
            raise ValueError(f"Unsupported spatial pooling {global_pool!r}")
        self.pool = global_pool
        self.features_only = features_only
        self.out_indices = out_indices
        self.grad_checkpointing = False
        block = Bottleneck if bottleneck else BasicBlock
        width = 64
        self.conv1 = nn.Conv2d(in_chans, width, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.act1 = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        for i, (planes, depth) in enumerate(zip(channels, depths, strict=True)):
            stride = 2 if i else 1
            output = planes * block.expansion
            projection = None
            if stride != 1 or output != width:
                projection = nn.Sequential(nn.Conv2d(width, output, 1, stride, bias=False), nn.BatchNorm2d(output))
            blocks = [block(width, planes, stride, projection)]
            blocks.extend(block(output, planes) for _ in range(depth - 1))
            setattr(self, f"layer{i+1}", nn.Sequential(*blocks))
            width = output
        self.dropout = nn.Dropout(drop_rate)
        self.fc = nn.Linear(width, num_classes) if num_classes else nn.Identity()

    def set_grad_checkpointing(self, enable=True):
        self.grad_checkpointing = enable

    def forward_intermediates(self, x, indices=None):
        selected = set(range(5)) if indices is None else {range(5)[i] for i in indices}
        x = self.act1(self.bn1(self.conv1(x)))
        states = [x] if 0 in selected else []
        x = self.maxpool(x)
        for i, layer in enumerate((self.layer1, self.layer2, self.layer3, self.layer4), 1):
            x = checkpoint(layer, x, use_reentrant=False) if self.grad_checkpointing and self.training else layer(x)
            if i in selected:
                states.append(x)
        return x, states

    def forward_features(self, x):
        return self.forward_intermediates(x, ())[0]

    def forward_head(self, x):
        if self.pool:
            x = x.mean((-2, -1)) if self.pool == "avg" else torch.amax(x, (-2, -1))
        return self.fc(self.dropout(x))

    def forward(self, x):
        if self.features_only:
            return self.forward_intermediates(x, self.out_indices)[1]
        return self.forward_head(self.forward_features(x))


def build_backbone(architecture, num_classes, options):
    name = architecture.split(".", 1)[0]
    if name == "fastvit_mci3":
        from gptqmodel_torch.fastvlm.mci3 import FastVLMEncoder

        if num_classes:
            raise ValueError("FastVLM encoder has no classifier")
        return FastVLMEncoder(**options)
    if name in _RESNETS:
        return ResidualVision(*_RESNETS[name], num_classes=num_classes, **options)
    if name == "mobilenetv3_small_100":
        from gptqmodel_torch.mobilenetv3 import MobileNetV3Small

        return MobileNetV3Small(num_classes=num_classes, **options)
    if name == "mobilenetv5_300m_enc":
        from gptqmodel_torch.mobilenetv5 import MobileNetV5Encoder

        if num_classes:
            raise ValueError("MobileNetV5 encoder has no classifier")
        return MobileNetV5Encoder(**options)
    from gptqmodel_torch.vision_transformer import VISION_PRESETS, vision_transformer

    if name in VISION_PRESETS:
        return vision_transformer(name, num_classes=num_classes, **options)
    raise ValueError(f"No native vision backbone registered for {architecture!r}")
