# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..runtime import ModelOutput, can_return_tuple, capture_outputs
from ..vit.modeling import ViTAttn, ViTBackbone, ViTEncoder, ViTLayer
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


class PoseExpertLayer(ViTLayer):
    def __init__(self, config):
        super().__init__(config)
        self.mlp.down = nn.Linear(config.intermediate_size, config.hidden_size - config.part_features)
        self.mlp.experts = nn.ModuleList(
            nn.Linear(config.intermediate_size, config.part_features) for _ in range(config.experts)
        )

    def forward(self, hidden_states, attention_mask=None, dataset_index=None, use_cache=False):
        attn, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask)
        residual = hidden_states + attn
        x = self.mlp.activation_fn(self.mlp.up(self.post_attn_layernorm(residual)))
        shared = self.mlp.down(x)
        specific = x.new_empty(*x.shape[:-1], self.mlp.experts[0].out_features)
        for index, expert in enumerate(self.mlp.experts):
            rows = dataset_index == index
            specific[rows] = expert(x[rows])
        return residual + torch.cat((shared, specific), dim=-1)


class PoseExpertEncoder(ViTEncoder):
    layer_class = PoseExpertLayer


class PoseExpertBackbone(PoseBackbone):
    encoder_class = PoseExpertEncoder


class PoseClassicHead(nn.Module):
    def __init__(self, width, labels):
        super().__init__()
        self.deconv1 = nn.ConvTranspose2d(width, 256, 4, stride=2, padding=1, bias=False)
        self.batchnorm1 = nn.BatchNorm2d(256)
        self.deconv2 = nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(256)
        self.conv = nn.Conv2d(256, labels, 1)

    def forward(self, grid):
        x = self.batchnorm1(self.deconv1(grid)).relu()
        return self.conv(self.batchnorm2(self.deconv2(x)).relu())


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
    _no_split_modules = ["ViTLayer", "PoseExpertLayer"]
    _can_record_outputs = {"attentions": ViTAttn, "hidden_states": ViTLayer}
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        backbone = config.encoder_config()
        self.experts = backbone.experts
        self.vit = PoseExpertBackbone(backbone) if self.experts > 1 else PoseBackbone(backbone)
        if config.use_simple_decoder:
            self.head = nn.Module()
            self.head.conv = nn.Conv2d(backbone.hidden_size, config.num_labels, 3, padding=1)
        else:
            self.head = PoseClassicHead(backbone.hidden_size, config.num_labels)
        self.post_init()

    def get_input_embeddings(self):
        return self.vit.embedder.patch_embedding

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, dataset_index=None, labels=None, flip_pairs=None, **kwargs):
        if labels is not None or flip_pairs is not None:
            raise NotImplementedError("ViTPose supports unflipped inference only")
        if pixel_values.ndim != 4 or pixel_values.shape[1:] != (3, 256, 192):
            raise ValueError("ViTPose requires RGB crops of height 256 and width 192")
        if self.experts > 1:
            if (
                not torch.is_tensor(dataset_index) or dataset_index.shape != (pixel_values.shape[0],)
                or dataset_index.dtype not in (torch.int32, torch.int64)
                or ((dataset_index < 0) | (dataset_index >= self.experts)).any()
            ):
                raise ValueError("ViTPose++ needs a valid integer dataset_index for each crop")
            encoded = self.vit(pixel_values, dataset_index=dataset_index.to(pixel_values.device))
        else:
            encoded = self.vit(pixel_values)
        grid = encoded.transpose(1, 2).unflatten(-1, (16, 12))
        if not self.config.use_simple_decoder:
            return PoseOutput(heatmaps=self.head(grid))
        features = F.interpolate(
            grid.relu(), scale_factor=self.config.scale_factor, mode="bilinear", align_corners=False
        )
        return PoseOutput(heatmaps=self.head.conv(features))
