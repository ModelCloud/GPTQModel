# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA

from ..depth_anything.modeling import DepthAnythingOutput
from ..model_entry import TypedModelBase
from ..runtime import can_return_tuple
from ..segformer.modeling import SegformerEncoder, SegformerModel
from .checkpoint import normalize_checkpoint_state
from .configuration import GLPNConfig


def _upsample(feature):
    return F.interpolate(feature, scale_factor=2, mode="bilinear", align_corners=False)


def _conv_block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU())


class GLPNStage(nn.Module):
    def __init__(self, inputs, width, *, fuse):
        super().__init__()
        self.projection = nn.Conv2d(inputs, width, 1) if inputs != width else nn.Identity()
        if fuse:
            self.fusion = nn.Sequential(
                _conv_block(2 * width, width),
                _conv_block(width, width // 2),
                nn.Conv2d(width // 2, 2, 3, padding=1),
                nn.Sigmoid(),
            )

    def forward(self, feature, previous):
        local = self.projection(feature)
        if previous is not None:
            weights = self.fusion(torch.cat((local, previous), dim=1))
            local = local * weights[:, :1] + previous * weights[:, 1:]
        return _upsample(local)


class GLPNDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stages = nn.ModuleList(
            GLPNStage(inputs, config.decoder_hidden_size, fuse=index > 0)
            for index, inputs in enumerate(reversed(config.hidden_sizes))
        )

    def forward(self, features):
        result = None
        for stage, feature in zip(self.stages, reversed(features), strict=True):
            result = stage(feature, result)
        return _upsample(result)


class GLPNForDepthEstimation(TypedModelBase):
    config_class = GLPNConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = SDPA
    no_split_modules = ["SegformerLayer"]
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.encoder = SegformerEncoder(config)
        self.decoder = GLPNDecoder(config)
        width = config.decoder_hidden_size
        self.depth_head = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, 1, 3, padding=1),
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.encoder.stages[0].patch_embedding

    @can_return_tuple
    def forward(self, pixel_values, labels=None, output_hidden_states=None, **kwargs):
        if labels is not None:
            raise ValueError("GLPN supports depth inference and activation calibration")
        if pixel_values.ndim != 4 or not pixel_values.numel() or any(dim % 32 for dim in pixel_values.shape[-2:]):
            raise ValueError("GLPN requires a nonempty BCHW batch with height and width divisible by 32")
        trace = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        features = self.encoder(pixel_values)
        depth = self.depth_head(self.decoder(features)).squeeze(1).sigmoid() * self.config.max_depth
        return DepthAnythingOutput(predicted_depth=depth, hidden_states=features if trace else None)


class GLPNModel(SegformerModel):
    config_class = GLPNConfig
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    _keys_to_ignore_on_load_unexpected = [r"^decoder\.stages\.", r"^head\.head\.", r"^depth_head\."]
