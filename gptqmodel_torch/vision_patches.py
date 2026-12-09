# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Patch-grid indexing and neighborhood packing shared by vision ports."""

import math

import torch


def patch_position_ids(mask, side):
    height = mask[:, :, 0].sum(-1).clamp_min(1)
    width = mask[:, 0, :].sum(-1).clamp_min(1)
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
