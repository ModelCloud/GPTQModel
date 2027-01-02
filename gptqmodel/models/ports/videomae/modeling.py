# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tubelet projection, masked reconstruction and action classification."""

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import Objective

from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutput, SequenceClassifierOutput, can_return_tuple, capture_outputs
from ..vit.configuration import ViTConfig
from ..vit.modeling import ViTAttn, ViTEncoder, ViTLayer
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
        return tokens + _positions(tokens)


def _positions(tokens):
    _, length, width = tokens.shape
    channels = torch.arange(0, width, 2, device=tokens.device, dtype=torch.float64)
    angles = torch.outer(torch.arange(length, device=tokens.device), 10000.0 ** (-channels / width))
    position = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
    return position[:, :width].to(tokens.dtype)


class VideoMAEBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedder = VideoMAEEmbeddings(config)
        self.final_layernorm = nn.Identity() if config.use_mean_pooling else nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.encoder = ViTEncoder(config)
        for layer in self.encoder.layers:
            layer.self_attn.k.register_parameter("bias", None)

    def forward(self, pixels, mask=None, *, reconstruct=False):
        config = self.config
        if pixels.shape[1:] != (config.num_frames, config.channels, config.image_size, config.image_size):
            raise ValueError("VideoMAE requires the configured frame count and dimensions")
        tokens = self.embedder(pixels)
        if reconstruct and mask is None:
            raise ValueError("A tubelet mask is required for reconstruction")
        if mask is not None:
            batch, count, width = tokens.shape
            if mask.dtype != torch.bool or mask.shape != (batch, count):
                raise ValueError("Provide one boolean per tubelet")
            mask = mask.to(tokens.device)
            counts = mask.sum(dim=1)
            if not batch or not (counts == counts[0]).all() or counts[0] == count:
                raise ValueError("Leave the same positive number of visible tubelets per clip")
            if reconstruct and not counts[0]:
                raise ValueError("Mask at least one tubelet for reconstruction")
            tokens = tokens[~mask].reshape(batch, -1, width)
        return self.final_layernorm(self.encoder(tokens).last_hidden_state)


class VideoMAEBase(TypedModelBase):
    config_class = VideoMAEConfig
    base_model_prefix = "videomae"
    main_input_name = "pixel_values"
    input_modalities = ("video",)
    attn_features = SDPA
    no_split_modules = ["ViTLayer"]
    _can_record_outputs = {"attentions": ViTAttn, "hidden_states": ViTLayer}
    _owns_checkpoint_key_normalization = True
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def get_input_embeddings(self):
        return None


class VideoMAEModel(VideoMAEBase):
    _keys_to_ignore_on_load_unexpected = [r"^(?:classifier|fc_norm)\.(?:weight|bias)$"]

    def __init__(self, config):
        super().__init__(config)
        self.videomae = VideoMAEBackbone(config)
        self.post_init()

    @can_return_tuple
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, bool_masked_pos=None, **kwargs):
        return BaseModelOutput(last_hidden_state=self.videomae(pixel_values, bool_masked_pos))


class VideoMAEForVideoClassification(VideoMAEBase):
    objective = Objective.VIDEO_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.videomae = VideoMAEBackbone(config)
        self.fc_norm = nn.LayerNorm(config.hidden_size, eps=1e-5) if config.use_mean_pooling else None
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, labels=None, **kwargs):
        if labels is not None:
            raise NotImplementedError("VideoMAE supports classifier inference only")
        hidden = self.videomae(pixel_values)
        pooled = self.fc_norm(hidden.mean(dim=1)) if self.fc_norm is not None else hidden[:, 0]
        return SequenceClassifierOutput(logits=self.classifier(pooled))


class VideoMAEDecoder(ViTEncoder):
    def __init__(self, config):
        width = config.decoder_hidden_size
        super().__init__(ViTConfig(
            hidden_size=width, intermediate_size=config.decoder_intermediate_size,
            num_attention_heads=config.decoder_num_attention_heads, num_hidden_layers=config.decoder_num_hidden_layers,
            hidden_act=config.hidden_act, qkv_bias=config.qkv_bias, layer_norm_eps=config.layer_norm_eps,
            attention_dropout=config.attention_dropout, attn_implementation=config.resolved_attn,
        ))
        for layer in self.layers:
            layer.self_attn.k.register_parameter("bias", None)
        self.mask_embedding = nn.Parameter(torch.zeros(1, 1, width))
        self.input_projection = nn.Linear(config.hidden_size, width, bias=False)
        self.final_layernorm = nn.LayerNorm(width)
        self.prediction = nn.Linear(width, config.tubelet_size * config.channels * config.patch_size**2)

    def forward(self, encoded, mask):
        visible = self.input_projection(encoded)
        batch, kept, width = visible.shape
        missing = mask.size(1) - kept
        tokens = torch.cat((visible, self.mask_embedding.expand(batch, missing, width)), dim=1)
        positions = _positions(tokens).expand_as(tokens)
        order = mask.to(torch.long).argsort(dim=1, stable=True)
        hidden = super().forward(tokens + positions.gather(1, order.unsqueeze(-1).expand_as(tokens))).last_hidden_state
        return self.prediction(self.final_layernorm(hidden[:, kept:]))


class VideoMAEForPreTraining(VideoMAEBase):
    def __init__(self, config):
        super().__init__(config)
        if config.norm_pix_loss and config.tubelet_size * config.patch_size**2 == 1:
            raise ValueError("VideoMAE normalized pixel loss requires at least two samples per channel in each tubelet")
        self.videomae = VideoMAEBackbone(config)
        self.decoder = VideoMAEDecoder(config)
        self.post_init()

    def _targets(self, pixels):
        config = self.config
        t, p = config.tubelet_size, config.patch_size
        b, frames, channels, height, width = pixels.shape
        if channels == 3:
            pixels = pixels * pixels.new_tensor([0.229, 0.224, 0.225])[:, None, None] + pixels.new_tensor(
                [0.485, 0.456, 0.406])[:, None, None]
        cubes = pixels.reshape(b, frames // t, t, channels, height // p, p, width // p, p)
        patches = cubes.permute(0, 1, 4, 6, 2, 5, 7, 3).reshape(b, -1, t * p * p, channels)
        if config.norm_pix_loss:
            patches = (patches - patches.mean(2, keepdim=True)) / (patches.std(2, keepdim=True) + 1e-6)
        return patches.flatten(2)

    @can_return_tuple
    def forward(self, pixel_values, bool_masked_pos, **kwargs):
        encoded = self.videomae(pixel_values, bool_masked_pos, reconstruct=True)
        mask = bool_masked_pos.to(encoded.device)
        logits = self.decoder(encoded, mask)
        target = self._targets(pixel_values.to(mask.device))[mask].reshape_as(logits)
        return SequenceClassifierOutput(logits=logits, loss=(logits - target).square().mean())
