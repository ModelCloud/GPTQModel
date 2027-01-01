# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Variable-resolution SigLIP2 patch and position embeddings."""

import math

import torch
from torch import nn


class Siglip2VisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.patch_size = config.patch_size
        self.num_patches = config.patches
        self.position_embedding_size = math.isqrt(self.num_patches)
        self.patch_embedding = nn.Linear(config.channels * self.patch_size**2, self.embed_dim)
        self.position_embedding = nn.Embedding(self.num_patches, self.embed_dim)

    @staticmethod
    def resize_positional_embeddings(positional_embeddings, spatial_shapes, max_length):
        torch._assert((spatial_shapes > 0).all(), "Spatial dimensions must be positive.")
        torch._assert((spatial_shapes.prod(-1) <= max_length).all(), "Patch grid exceeds sequence length.")
        side = positional_embeddings.shape[0]
        shapes = spatial_shapes.to(device=positional_embeddings.device, dtype=torch.float32)[:, None, :]
        offsets = torch.arange(max_length, device=shapes.device, dtype=shapes.dtype)[None, :, None]
        rows = torch.div(offsets, shapes[..., 1:], rounding_mode="floor")
        cols = offsets - rows * shapes[..., 1:]
        coords = torch.cat((rows, cols), -1) * (offsets < shapes.prod(-1, keepdim=True))

        # Antialiased bilinear interpolation uses wider tent kernels for downsampling.
        scale = side / shapes
        centers = (coords + 0.5) * scale - 0.5
        source = torch.arange(side, device=centers.device, dtype=centers.dtype)
        distance = (source - centers.unsqueeze(-1)).abs()
        weights = (1 - distance / scale.clamp_min(1).unsqueeze(-1)).clamp_min(0)
        weights = weights / weights.sum(-1, keepdim=True)
        embeddings = positional_embeddings.flatten(0, 1)
        # Keep the two-axis product bounded while preserving the original weighted reduction.
        max_kernel_bytes = 32 * 1024**2
        bytes_per_position = weights.shape[0] * side**2 * weights.element_size()
        if embeddings.dtype != weights.dtype:
            bytes_per_position += weights.shape[0] * side**2 * embeddings.element_size()
        chunk_size = max(1, max_kernel_bytes // max(bytes_per_position, 1))
        result = []
        for chunk in weights.split(chunk_size, dim=1):
            kernels = chunk[:, :, 0, :, None] * chunk[:, :, 1, None, :]
            result.append(kernels.flatten(2).to(embeddings.dtype) @ embeddings)
        return result[0] if len(result) == 1 else torch.cat(result, dim=1)

    def forward(self, pixel_values, spatial_shapes):
        if pixel_values.ndim != 3 or spatial_shapes.shape != (pixel_values.shape[0], 2):
            raise ValueError("SigLIP2 requires one spatial grid per image in the patch batch")
        embedded = self.patch_embedding(pixel_values.to(self.patch_embedding.weight.dtype))
        grid = self.position_embedding.weight.view(self.position_embedding_size, self.position_embedding_size, -1)
        return embedded + self.resize_positional_embeddings(grid, spatial_shapes, embedded.shape[1])
