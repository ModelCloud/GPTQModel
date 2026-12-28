# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Eager attention for IQuest-Q1's grouped queries and learned sink keys."""

import torch


_SCORE_TILE_ELEMENTS = 1 << 22


def validate_attention_mask(mask, batch, heads, queries, keys):
    if mask is None:
        return
    if not isinstance(mask, torch.Tensor):
        raise ValueError("attention_mask must be a 2-D padding mask or a 4-D attention mask")
    if mask.ndim == 2 and mask.shape == (batch, keys):
        return
    if mask.ndim == 4 and all(
        actual in (1, expected)
        for actual, expected in zip(mask.shape, (batch, heads, queries, keys), strict=True)
    ):
        return
    raise ValueError(
        f"attention_mask must match [{batch}, {keys}] or broadcast to "
        f"[{batch}, {heads}, {queries}, {keys}]; got {tuple(mask.shape)}"
    )


def prepare_attention_mask(mask, batch, heads, queries, keys, device):
    validate_attention_mask(mask, batch, heads, queries, keys)
    if mask is None:
        return None
    if mask.ndim == 2:
        return mask.to(device=device, dtype=torch.bool)[:, None, None, :]
    mask = mask.to(device=device)
    return mask if mask.dtype == torch.bool else mask == 0


def attention_visibility(query_positions, key_positions, window, mask):
    allowed = key_positions[:, None, :] <= query_positions[:, :, None]
    if window is not None:
        allowed &= query_positions[:, :, None] - key_positions[:, None, :] < window
    allowed = allowed.unsqueeze(1)
    return allowed if mask is None else allowed & mask


def attention_context(q, k, v, query_positions, key_positions, mask, *, window, scale, sink_key):
    """Compute the released probability rounding with bounded query tiles."""
    batch, heads, queries, width = q.shape
    kv_heads, keys = k.shape[1:3]
    groups = heads // kv_heads
    mask = prepare_attention_mask(mask, batch, heads, queries, keys, q.device)
    tile = max(1, _SCORE_TILE_ELEMENTS // max(1, batch * heads * keys))
    k_transposed = k.float().transpose(-2, -1)
    values = v.float()
    sink = sink_key.float()[None, :, None, None, :] if sink_key is not None else None
    blocks = []
    for start in range(0, queries, tile):
        stop = min(start + tile, queries)
        rows = stop - start
        q_block = q[:, :, start:stop].float()
        grouped_q = q_block.reshape(batch, kv_heads, groups * rows, width)
        scores = (grouped_q @ k_transposed).reshape(batch, heads, rows, keys) * scale
        mask_block = mask
        if mask is not None and mask.shape[-2] != 1:
            mask_block = mask[..., start:stop, :]
        allowed = attention_visibility(query_positions[:, start:stop], key_positions, window, mask_block)
        scores = scores.masked_fill(~allowed, float("-inf"))
        row_max = scores.amax(dim=-1, keepdim=True)
        finite = row_max.isfinite()
        safe_max = torch.where(finite, row_max, 0.0)
        probabilities = torch.where(finite, (scores - safe_max).exp(), 0.0)
        denominator = probabilities.sum(dim=-1, keepdim=True)
        rounded = probabilities.to(v.dtype).float().reshape(batch, kv_heads, groups * rows, keys)
        context = (rounded @ values).reshape(batch, heads, rows, width)
        context = (context / torch.where(denominator > 0, denominator, 1.0)).to(v.dtype)
        if sink is not None:
            sink_logits = (q_block.reshape(batch, kv_heads, groups, rows, width) * sink).sum(dim=-1)
            sink_logits = sink_logits.reshape(batch, heads, rows) * scale
            phi = torch.sigmoid(torch.logsumexp(scores, dim=-1) - sink_logits)
            context = (context.float() * phi.unsqueeze(-1)).to(v.dtype)
        blocks.append(context)
    return torch.cat(blocks, dim=-2)
