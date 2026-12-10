# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared spatial positions and temporal pooling for MoonViT vision towers."""

import torch
from torch.nn import functional as F

from .qwen2_vl import _vision_grid
from .vision_patches import patch_windows


def moonvit_grids(pixels, grid, patch, kernel, max_frames, name):
    if (
        not isinstance(pixels, torch.Tensor) or not pixels.is_floating_point()
        or pixels.ndim != 4 or pixels.shape[1:] != (patch.in_channels, *patch.kernel_size)
    ):
        raise ValueError(f"{name} expects prepared [patches, channels, height, width] pixels")
    if not isinstance(grid, torch.Tensor) or grid.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} expects an integer [media, 3] grid")
    grids = list(_vision_grid(grid, 1, patch.weight.device, patch_count=pixels.size(0)))
    kh, kw = kernel
    if any(t > max_frames or h % kh or w % kw for t, h, w, _ in grids):
        raise ValueError(f"{name} grid exceeds the frame limit or has incomplete spatial merge blocks")
    return grids


def moonvit_position_tables(spatial, grids, head_dim, theta, max_frames, interpolation):
    device, dtype = spatial.device, spatial.dtype
    pairs = spatial.size(-1) // 2
    times = torch.arange(max_frames, device=device, dtype=torch.float32)[:, None]
    temporal = times * 10000 ** (-torch.arange(pairs, device=device, dtype=torch.float32) / pairs)
    temporal = torch.cat((temporal.sin(), temporal.cos()), dim=-1).to(dtype)
    positions, angles = [], []
    half = head_dim // 2
    inverse = 1.0 / theta ** (torch.arange(0, half, 2, device=device, dtype=torch.float32) / half)
    for t, h, w, coords in grids:
        resized = spatial
        if resized.shape[:2] != (h, w):
            resized = F.interpolate(
                resized.permute(2, 0, 1).unsqueeze(0).float(), (h, w), mode=interpolation, align_corners=False,
            ).squeeze(0).permute(1, 2, 0).to(dtype)
        positions.append(resized.flatten(0, 1) if t == 1 else (resized[None] + temporal[:t, None, None]).flatten(0, 2))
        # Alternate horizontal and vertical phases at each frequency.
        phase = coords.flip(-1).float().unsqueeze(1) * inverse[:, None]
        angles.append(phase.flatten(1).repeat(t, 1))
    return torch.cat(positions), torch.cat(angles)


def moonvit_merge(tokens, grids, lengths, kernel):
    merged = [
        patch_windows(chunk.reshape(t, h * w, -1).mean(0), (h, w), kernel)
        for chunk, (t, h, w, _) in zip(tokens.split(lengths), grids, strict=True)
    ]
    return torch.cat(merged), tuple(block.size(0) for block in merged)
