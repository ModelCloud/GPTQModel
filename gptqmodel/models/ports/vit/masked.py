# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Reconstruct image pixels from the encoded patch grid."""

import torch
from torch import nn

from ..runtime import can_return_tuple, capture_outputs
from ..runtime import initialization as init
from ..swin.modeling import SwinReconstructionOutput, masked_pixel_loss, reconstruction_decoder
from .modeling import ViTModelBase


def validate_mask(config, pixel_values, bool_masked_pos, interpolate_pos_encoding=False):
    if pixel_values.ndim != 4 or pixel_values.shape[1] != config.channels:
        raise ValueError("Reconstruction requires batched channel-first pixels")
    height, width = pixel_values.shape[-2:]
    if not interpolate_pos_encoding and (height, width) != (config.image_size,) * 2:
        raise ValueError("Use the configured image size or interpolate_pos_encoding=True")
    patch = config.patch_size
    if min(height, width) < patch or height % patch or width % patch:
        raise ValueError("Reconstruction requires complete patches")
    if bool_masked_pos is not None:
        if config.encoder_stride != patch:
            raise ValueError("Masked reconstruction requires encoder_stride equal to patch_size")
        if bool_masked_pos.dtype != torch.bool or bool_masked_pos.shape != (pixel_values.size(0), height * width // patch**2):
            raise ValueError("bool_masked_pos requires one boolean per patch per image")


def reconstruct(config, decoder, patches, pixel_values, bool_masked_pos):
    patch = config.patch_size
    grid = (pixel_values.size(2) // patch, pixel_values.size(3) // patch)
    pixels = decoder(patches.transpose(1, 2).unflatten(-1, grid))
    loss = masked_pixel_loss(pixel_values, pixels, bool_masked_pos, patch)
    return SwinReconstructionOutput(loss=loss, reconstruction=pixels)


class ViTForMaskedImageModeling(ViTModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.vit.embedder.mask_embedding = nn.Parameter(torch.empty(1, 1, config.hidden_size))
        self.decoder = reconstruction_decoder(config)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if module is self.vit.embedder:
            init.zeros_(module.mask_embedding)

    @can_return_tuple
    @capture_outputs
    def forward(self, pixel_values, bool_masked_pos=None, interpolate_pos_encoding=False, **kwargs):
        validate_mask(self.config, pixel_values, bool_masked_pos, interpolate_pos_encoding)
        patches = self.vit(pixel_values, bool_masked_pos)[:, 1:]
        return reconstruct(self.config, self.decoder, patches, pixel_values, bool_masked_pos)
