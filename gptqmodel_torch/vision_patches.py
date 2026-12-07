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


def merge_square_patches(features, scale):
    batch, patches, width = features.shape
    side = math.isqrt(patches)
    if side * side != patches or side % scale:
        raise ValueError("Expected a square patch grid divisible by scale_factor")
    merged = side // scale
    blocks = features.reshape(batch, merged, scale, merged, scale, width)
    return blocks.transpose(2, 3).reshape(batch, merged * merged, -1)
