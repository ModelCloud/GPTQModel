# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tubelet projection and mean-pooled action classification."""

import torch
from torch import nn

from ..model_entry import TypedModelBase
from ..runtime import SequenceClassifierOutput, can_return_tuple, capture_outputs
from ..vit.modeling import ViTAttention, ViTEncoder, ViTLayer
from .checkpoint import normalize_checkpoint_state
from .configuration import VideoMAEConfig


class VideoMAEEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        tubelet = (config.tubelet_size, config.patch_size, config.patch_size)
        self.patch_embedding = nn.Conv3d(config.channels, config.hidden_size, tubelet, stride=tubelet)

    def forward(self, pixels):
        video = pixels.transpose(1, 2).to(self.patch_embedding.weight.dtype)
        tokens = self.patch_embedding(video).flatten(2).transpose(1, 2)
        _, length, width = tokens.shape
        channels = torch.arange(0, width, 2, device=tokens.device, dtype=torch.float64)
        angles = torch.outer(torch.arange(length, device=tokens.device), 10000.0 ** (-channels / width))
        position = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        return tokens + position[:, :width].to(tokens.dtype)


class VideoMAEBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedder = VideoMAEEmbeddings(config)
        self.encoder = ViTEncoder(config)
        for layer in self.encoder.layers:
            layer.self_attn.k.register_parameter("bias", None)

    def forward(self, pixels):
        return self.encoder(self.embedder(pixels)).last_hidden_state


class VideoMAEForVideoClassification(TypedModelBase):
    config_class = VideoMAEConfig
    base_model_prefix = "videomae"
    main_input_name = "pixel_values"
    input_modalities = ("video",)
    _supports_sdpa = True
    _no_split_modules = ["ViTLayer"]
    _can_record_outputs = {"attentions": ViTAttention, "hidden_states": ViTLayer}
    _owns_checkpoint_key_normalization = True
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        self.videomae = VideoMAEBackbone(config)
        self.fc_norm = nn.LayerNorm(config.hidden_size, eps=1e-5)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def get_input_embeddings(self):
        return None

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("VideoMAE supports classifier inference only")
        config = self.config
        if pixel_values.shape[1:] != (config.num_frames, config.channels, config.image_size, config.image_size):
            raise ValueError("VideoMAE expects a batch of clips with the configured frame count and dimensions")
        pooled = self.videomae(pixel_values).mean(dim=1)
        return SequenceClassifierOutput(logits=self.classifier(self.fc_norm(pooled)))
