# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Clean-room implementation from cleanroom/locateanything/SPEC.md; see NOTICE.
"""Integrated block-training visibility and shared inference masks."""

import torch

from gptqmodel_torch.locateanything_masks import (
    apply_cached_window,
    apply_uncached_windows,
    causal_visibility,
    window_positions,
)


def training_visibility(position_ids: torch.Tensor, block_size: int, causal_attn: bool) -> torch.Tensor:
    """Clean prefix plus block-diffusion blocks, split where positions drop."""
    batch_size, length = position_ids.shape
    device = position_ids.device
    index = torch.arange(length, device=device)
    q = index[:, None]
    k = index[None, :]
    tables = []
    for b in range(batch_size):
        pos = position_ids[b]
        drops = torch.nonzero(pos[1:] < pos[:-1]).flatten()
        split = int(drops[0]) + 1 if drops.numel() else -1
        clean = index < split
        block = torch.div(index - split, block_size, rounding_mode="floor")
        block_start = (split + block * block_size).clamp(0, length - 1)
        prefix_len = pos[block_start]
        in_blocks = ~clean
        both_clean = clean[:, None] & clean[None, :] & (k <= q)
        same_block = in_blocks[:, None] & in_blocks[None, :] & (block[:, None] == block[None, :])
        if causal_attn:
            same_block = same_block & (k <= q)
        block_to_clean = in_blocks[:, None] & clean[None, :] & (k < prefix_len[:, None])
        tables.append(both_clean | same_block | block_to_clean)
    return torch.stack(tables, dim=0)


def to_additive_mask(visible: torch.Tensor, dtype: torch.dtype, build_dtype: torch.dtype | None = None) -> torch.Tensor:
    build_dtype = build_dtype or dtype
    mask = torch.zeros(visible.shape, dtype=build_dtype, device=visible.device)
    mask = mask.masked_fill(~visible, float("-inf"))
    return mask.to(dtype).unsqueeze(1)


__all__ = [
    "apply_cached_window",
    "apply_uncached_windows",
    "causal_visibility",
    "to_additive_mask",
    "training_visibility",
    "window_positions",
]
