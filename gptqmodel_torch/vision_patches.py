# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Patch-grid indexing and neighborhood packing shared by vision ports."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SpatiotemporalPatchEmbedding(nn.Module):
    """Project one flattened video or image patch per row."""

    def __init__(self, channels, width, temporal_patch, spatial_patch, *, bias):
        super().__init__()
        kernel = (temporal_patch, spatial_patch, spatial_patch)
        self.proj = nn.Conv3d(channels, width, kernel, stride=kernel, bias=bias)

    def forward(self, pixels):
        shape = (-1, self.proj.in_channels, *self.proj.kernel_size)
        return self.proj(pixels.reshape(shape).to(self.proj.weight.dtype)).flatten(1)


def aligned_image_size(height, width, block, min_pixels, max_pixels, *, multiply_downscale=False, area_multiplier=1):
    """Choose patch-aligned dimensions under an image or whole-clip pixel budget."""
    if max(height, width) > 200 * min(height, width):
        raise ValueError("Image aspect ratio must be at most 200")
    dims = height, width
    aligned = tuple(round(dim / block) * block for dim in dims)
    area = area_multiplier * math.prod(aligned)
    original = area_multiplier * height * width
    if area < min_pixels:
        scale = math.sqrt(min_pixels / original)
        return tuple(math.ceil(dim * scale / block) * block for dim in dims)
    if area > max_pixels:
        if multiply_downscale:
            scale = math.sqrt(max_pixels / original)
            scaled = tuple(dim * scale for dim in dims)
        else:
            # Qwen floors the result of division. Reciprocal multiplication can
            # round to the other side of an exact patch boundary.
            reduction = math.sqrt(original / max_pixels)
            scaled = tuple(dim / reduction for dim in dims)
        return tuple(max(1, math.floor(dim / block)) * block for dim in scaled)
    return aligned


def frame_patch_rows(frames, patch, merge, *, temporal_repeat=1):
    """Flatten spatial patches in merge-block order, repeating each still frame if needed."""
    count, channels, height, width = frames.shape
    if any(dim % (patch * merge) for dim in (height, width)):
        raise ValueError("Frames must contain complete spatial merge blocks")
    tiles = frames.unfold(2, patch, patch).unfold(3, patch, patch)
    tiles = tiles.unflatten(2, (-1, merge)).unflatten(4, (-1, merge))
    tiles = tiles.permute(0, 2, 4, 3, 5, 1, 6, 7)
    tiles = tiles.unsqueeze(-3).expand(*tiles.shape[:-2], temporal_repeat, patch, patch)
    return tiles.reshape(-1, channels * temporal_repeat * patch**2), (count, height // patch, width // patch)


def patch_position_ids(mask, side, *, reciprocal_step=False):
    height = mask[:, :, 0].sum(-1).clamp_min(1)
    width = mask[:, 0, :].sum(-1).clamp_min(1)
    if reciprocal_step:
        # Idefics indexes a normalized grid with two FP32 step sizes.
        # CUDA division can place a coordinate below its own bucket boundary.
        step = 1.0 / side
        buckets = torch.arange(step, 1.0, step, dtype=torch.float32, device=mask.device)
        rows = torch.arange(mask.size(1), dtype=torch.float32, device=mask.device)
        cols = torch.arange(mask.size(2), dtype=torch.float32, device=mask.device)
        rows = (height.float().reciprocal()[:, None] * rows).clamp_max(1 - 1e-6)
        cols = (width.float().reciprocal()[:, None] * cols).clamp_max(1 - 1e-6)
    else:
        buckets = torch.arange(1, side, device=mask.device).float() / side
        rows = torch.arange(mask.size(1), device=mask.device)[None] / height[:, None]
        cols = torch.arange(mask.size(2), device=mask.device)[None] / width[:, None]
    y = torch.bucketize(rows, buckets, right=True)
    x = torch.bucketize(cols, buckets, right=True)
    return (y[:, :, None] * side + x[:, None]).masked_fill(~mask.bool(), 0).flatten(1)


def patch_windows(features, grid, window):
    """Gather rectangular patch neighborhoods in image order."""
    rows, columns = grid
    height, width = window
    if features.size(-2) != rows * columns or rows % height or columns % width:
        raise ValueError("Patch grid must be divisible by the window in both dimensions")
    blocks = features.unflatten(-2, (rows // height, height, columns // width, width))
    return blocks.transpose(-4, -3).flatten(-5, -4).flatten(-3, -2)


def pack_image_tiles(tiles, patch):
    """Arrange normalized CHW image tiles as one patch row and preserve their grids."""
    height, width = patch
    packed, grids = [], []
    for tile in tiles:
        if tile.ndim != 3 or tile.size(1) < height or tile.size(2) < width or tile.size(1) % height or tile.size(2) % width:
            raise ValueError("Image tiles must have shape [channels, height, width] with complete patches")
        patches = tile.unfold(1, height, height).unfold(2, width, width)
        packed.append(patches.permute(0, 3, 1, 2, 4).reshape(tile.size(0), height, -1))
        grids.append(patches.shape[1:3])
    if not packed:
        raise ValueError("At least one image tile is required")
    return torch.cat(packed, dim=-1).unsqueeze(0), torch.tensor(grids, dtype=torch.int32, device=packed[0].device)


def merge_square_patches(features, scale):
    patches = features.size(1)
    side = math.isqrt(patches)
    if side * side != patches or side % scale:
        raise ValueError("Expected a square patch grid divisible by scale_factor")
    return patch_windows(features, (side, side), (scale, scale)).flatten(-2)


def compute_retention_mask(video_embeds, num_tubelets, q):
    """Keep the first tubelet and the remaining features with the largest temporal change."""
    frames = video_embeds.reshape(num_tubelets, -1, video_embeds.shape[-1])
    change = 1 - F.cosine_similarity(frames[1:], frames[:-1], dim=-1)
    scores = torch.cat((frames.new_full((1, frames.shape[1]), 255), change), dim=0).flatten()
    keep = max(frames.shape[1], int(scores.numel() * (1 - q)))
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(
        0, scores.argsort(descending=True, stable=True)[:keep], True
    )
