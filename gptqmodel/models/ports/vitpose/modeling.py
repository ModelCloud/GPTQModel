# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple, capture_outputs
from ..vit.modeling import ViTAttention, ViTBackbone, ViTLayer
from .checkpoint import normalize_checkpoint_state
from .configuration import VitPoseConfig


class PoseEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, config.hidden_size, 16, stride=16, padding=2)
        self.position_embedding = nn.Parameter(torch.zeros(1, 193, config.hidden_size))

    def forward(self, pixels):
        patches = self.patch_embedding(pixels).flatten(2).transpose(1, 2)
        return patches + self.position_embedding[:, 1:] + self.position_embedding[:, :1]


class PoseBackbone(ViTBackbone):
    embedder_class = PoseEmbeddings


@dataclass
class PoseOutput(ModelOutput):
    heatmaps: torch.Tensor | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None


class VitPoseForPoseEstimation(TypedModelBase):
    config_class = VitPoseConfig
    base_model_prefix = "vit"
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["ViTLayer"]
    _can_record_outputs = {"attentions": ViTAttention, "hidden_states": ViTLayer}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        backbone = config.encoder_config()
        self.vit = PoseBackbone(backbone)
        self.head = nn.Module()
        self.head.conv = nn.Conv2d(backbone.hidden_size, config.num_labels, 3, padding=1)
        self.post_init()

    def get_input_embeddings(self):
        return self.vit.embedder.patch_embedding

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, labels=None, flip_pairs=None, **kwargs):
        if labels is not None or flip_pairs is not None:
            raise NotImplementedError("ViTPose supports unflipped inference only")
        if pixel_values.ndim != 4 or pixel_values.shape[1:] != (3, 256, 192):
            raise ValueError("ViTPose requires RGB crops of height 256 and width 192")
        grid = self.vit(pixel_values).transpose(1, 2).unflatten(-1, (16, 12))
        features = F.interpolate(
            grid.relu(), scale_factor=self.config.scale_factor, mode="bilinear", align_corners=False
        )
        return PoseOutput(heatmaps=self.head.conv(features))
