# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Use three weight-standardized residual stages to form ViT patch tokens."""

from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import Objective

from ..depth_anything.modeling import DinoV2Embeddings
from ..vit.modeling import ViTBackbone, ViTForImageClassification
from ..vit_msn.modeling import ViTMSNModel
from .checkpoint import feature_key, normalize_checkpoint_state
from .configuration import ViTHybridConfig


def _pad_for_stride(x, kernel):
    height, width = x.shape[-2:]
    right = max(0, kernel - 2 + width % 2)
    bottom = max(0, kernel - 2 + height % 2)
    return F.pad(x, (right // 2, right - right // 2, bottom // 2, bottom - bottom // 2))


class StandardizedConv(nn.Conv2d):
    def __init__(self, source, target, kernel, stride=1):
        super().__init__(source, target, kernel, stride, padding=kernel // 2 if stride == 1 else 0, bias=False)

    def forward(self, x):
        if self.stride[0] == 2 and self.kernel_size[0] > 1:
            x = _pad_for_stride(x, self.kernel_size[0])
        # Each output filter is normalized over input channels and spatial taps.
        filters = self.weight.reshape(1, self.out_channels, -1)
        normalized = F.batch_norm(filters, None, None, training=True, eps=1e-8)
        return F.conv2d(x, normalized.view_as(self.weight), stride=self.stride, padding=self.padding)


class Projection(nn.Module):
    def __init__(self, source, target, kernel, stride, groups):
        super().__init__()
        self.conv = StandardizedConv(source, target, kernel, stride)
        self.norm = nn.GroupNorm(groups, target)

    def forward(self, x):
        return self.norm(self.conv(x))


class Bottleneck(nn.Module):
    def __init__(self, source, target, stride, groups):
        super().__init__()
        width = target // 4
        self.downsample = Projection(source, target, 1, stride, groups) if source != target or stride != 1 else nn.Identity()
        self.conv1 = StandardizedConv(source, width, 1)
        self.norm1 = nn.GroupNorm(groups, width)
        self.conv2 = StandardizedConv(width, width, 3, stride)
        self.norm2 = nn.GroupNorm(groups, width)
        self.conv3 = StandardizedConv(width, target, 1)
        self.norm3 = nn.GroupNorm(groups, target)

    def forward(self, x):
        hidden = F.relu(self.norm1(self.conv1(x)))
        hidden = F.relu(self.norm2(self.conv2(hidden)))
        return F.relu(self.norm3(self.conv3(hidden)) + self.downsample(x))


class Stage(nn.Module):
    def __init__(self, source, target, stride, groups, depth):
        super().__init__()
        self.layers = nn.Sequential(
            Bottleneck(source, target, stride, groups),
            *(Bottleneck(target, target, 1, groups) for _ in range(depth - 1)),
        )

    def forward(self, x):
        return self.layers(x)


class BiTBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        spec = config.backbone_config
        source, groups = spec["embedding_size"], spec["num_groups"]
        self.stem = Projection(config.channels, source, 7, 2, groups)
        self.stages = nn.Sequential()
        for index, depth in enumerate(spec["depths"]):
            target = spec["hidden_sizes"][index]
            self.stages.append(Stage(source, target, 1 if index == 0 else 2, groups, depth))
            source = target

    def forward(self, x):
        x = F.relu(self.stem(x))
        return self.stages(F.max_pool2d(_pad_for_stride(x, 3), 3, stride=2))


class HybridEmbeddings(DinoV2Embeddings):
    def __init__(self, config):
        super().__init__(config, patch_channels=config.backbone_config["hidden_sizes"][2],
                         position_grid=config.image_size // 16)
        self.backbone = BiTBackbone(config)

    def forward(self, pixel_values):
        features = self.backbone(pixel_values.to(self.patch_embedding.weight.dtype))
        return super().forward(features)


class ViTHybridModel(ViTMSNModel):
    config_class = ViTHybridConfig
    embedding_class = HybridEmbeddings
    _keys_to_ignore_on_load_unexpected = [r"^classifier\.(weight|bias)$"]

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, key_fn=feature_key)


class HybridBackbone(ViTBackbone):
    embedder_class = HybridEmbeddings


class ViTHybridForImageClassification(ViTForImageClassification):
    objective = Objective.IMAGE_CLASSIFICATION
    config_class = ViTHybridConfig
    backbone_class = HybridBackbone
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
