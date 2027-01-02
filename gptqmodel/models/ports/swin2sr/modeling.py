# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Residual shifted-window stages on a fixed-resolution grid."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutput, OutputRecorder, can_return_tuple, capture_outputs, merge_with_config_defaults
from ..runtime import initialization as init
from ..swin.checkpoint import normalize_checkpoint_state
from ..swin.modeling import SwinReconstructionOutput
from ..swinv2.modeling import Swinv2Stage, Swinv2WindowAttn
from .checkpoint import checkpoint_key
from .configuration import Swin2SRConfig


class Swin2SRPatchEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.proj = nn.Conv2d(config.embed_dim, config.embed_dim, 1)
        self.norm = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, features):
        tokens = self.proj(features).flatten(2).transpose(1, 2)
        return self.dropout(self.norm(tokens))


class Swin2SRStage(Swinv2Stage):
    def __init__(self, config, heads, rates):
        width = config.embed_dim
        super().__init__(config, width, heads, rates, downsample=False)
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.proj = nn.Conv2d(width, width, 1)

    def forward(self, hidden, height, width, **kwargs):
        features, weights = self.encode(hidden, height, width)
        grid = features.transpose(1, 2).unflatten(-1, (height, width))
        residual = self.proj(self.conv(grid)).flatten(2).transpose(1, 2)
        return hidden + residual, weights


class Swin2SRBase(TypedModelBase):
    config_class = Swin2SRConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _can_record_outputs = {
        "hidden_states": OutputRecorder(Swin2SRStage, index=0),
        "attentions": OutputRecorder(Swin2SRStage, index=1),
    }

    def __init__(self, config):
        super().__init__(config)
        width = config.embed_dim
        self.first_convolution = nn.Conv2d(config.channels, width, 3, padding=1)
        self.patch_embedding = Swin2SRPatchEmbedding(config)
        rates = torch.linspace(0, config.drop_path_rate, sum(config.depths), device="cpu").split(config.depths)
        self.stages = nn.ModuleList(
            Swin2SRStage(config, heads, stage_rates.tolist())
            for heads, stage_rates in zip(config.heads, rates, strict=True)
        )
        self.final_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.conv_after_body = nn.Conv2d(width, width, 3, padding=1)

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, checkpoint_key)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Swinv2WindowAttn):
            init.constant_(module.logit_scale, math.log(10))

    def get_input_embeddings(self):
        return self.first_convolution

    def _features(self, pixel_values):
        if pixel_values is None or pixel_values.ndim != 4 or pixel_values.shape[1] != 3 or not pixel_values.numel():
            raise ValueError("Swin2SR requires a nonempty [batch, 3, height, width] image tensor")
        pixels = pixel_values.to(self.first_convolution.weight.dtype)
        raw_h, raw_w = pixels.shape[-2:]
        size = self.config.window_size
        if -raw_h % size >= raw_h or -raw_w % size >= raw_w:
            raise ValueError("Image is too small for reflection padding. Pass the padded processor output.")
        if raw_h % size or raw_w % size:
            pixels = F.pad(pixels, (0, -raw_w % size, 0, -raw_h % size), mode="reflect")
        height, width = pixels.shape[-2:]
        mean = pixels.new_tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1)
        shallow = self.first_convolution((pixels - mean) * self.config.img_range)
        hidden = self.patch_embedding(shallow)
        for stage in self.stages:
            hidden, _ = stage(hidden, height=height, width=width)
        deep = self.final_layernorm(hidden).transpose(1, 2).unflatten(-1, (height, width))
        return shallow + self.conv_after_body(deep), mean


class Swin2SRModel(Swin2SRBase):
    _keys_to_ignore_on_load_unexpected = [r"^decoder\.0\.(weight|bias)$"]

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        features, _ = self._features(pixel_values)
        return BaseModelOutput(last_hidden_state=features)


class Swin2SRForImageSuperResolution(Swin2SRBase):
    def __init__(self, config):
        super().__init__(config)
        width = config.embed_dim
        self.decoder = nn.Sequential(
            nn.Conv2d(width, config.channels * config.upscale**2, 3, padding=1), nn.PixelShuffle(config.upscale)
        )
        self.post_init()

    @can_return_tuple
    @merge_with_config_defaults
    @capture_outputs
    def forward(self, pixel_values, **kwargs):
        features, mean = self._features(pixel_values)
        raw_h, raw_w = pixel_values.shape[-2:]
        restored = self.decoder(features) / self.config.img_range + mean
        scale = self.config.upscale
        return SwinReconstructionOutput(reconstruction=restored[:, :, :raw_h * scale, :raw_w * scale])
