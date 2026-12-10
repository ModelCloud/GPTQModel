# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Clean-room implementation from cleanroom/locateanything/SPEC.md; see NOTICE.
"""Visibility builders for the block-diffusion Qwen2 decoder (SPEC sections 6.3 and 6.4).

Every builder works on boolean visibility tables ``[B, L, K]`` (True = the query may attend
to the key). ``to_additive_mask`` turns a table into the ``[B, 1, L, K]`` 0/-inf mask the
native attention functions consume.
"""

from __future__ import annotations

import torch


def causal_visibility(
    batch_size: int,
    query_len: int,
    past_len: int,
    device,
    sliding_window: int | None = None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    key_len = past_len + query_len
    query_pos = torch.arange(query_len, device=device)[:, None] + past_len
    key_pos = torch.arange(key_len, device=device)[None, :]
    visible = key_pos <= query_pos
    if sliding_window is not None:
        visible = visible & (key_pos > query_pos - sliding_window)
    visible = visible.unsqueeze(0).expand(batch_size, query_len, key_len)
    if attention_mask is not None:
        if attention_mask.dim() != 2 or tuple(attention_mask.shape) != (batch_size, key_len):
            raise ValueError("attention_mask must include the cached prefix")
        visible = visible & attention_mask.to(device=device).bool()[:, None, :]
    return visible.clone()


def apply_cached_window(visible: torch.Tensor, block_size: int, causal_attn: bool) -> torch.Tensor:
    """Trailing MTP window on a cached decode: bidirectional inside, blind to its predecessor."""
    visible = visible.clone()
    query_len, key_len = visible.shape[-2:]
    rows = slice(max(query_len - block_size, 0), query_len)
    if not causal_attn:
        visible[:, rows, max(key_len - block_size, 0) :] = True
    predecessor = key_len - block_size - 1
    if predecessor >= 0:
        visible[:, rows, predecessor] = False
    return visible


def window_positions(input_ids: torch.Tensor, mask_token_id: int) -> torch.Tensor:
    """Positions that hold MASK or are directly followed by MASK."""
    is_mask = input_ids == mask_token_id
    followed = torch.zeros_like(is_mask)
    followed[..., :-1] = is_mask[..., 1:]
    return is_mask | followed


def apply_uncached_windows(
    visible: torch.Tensor,
    input_ids: torch.Tensor,
    mask_token_id: int,
    causal_attn: bool,
) -> torch.Tensor:
    """Speculative windows inside a full (past = 0) sequence."""
    visible = visible.clone()
    length = input_ids.shape[-1]
    device = input_ids.device
    index = torch.arange(length, device=device)
    rows = index[:, None]
    for b in range(input_ids.shape[0]):
        in_window = window_positions(input_ids[b], mask_token_id)
        if not bool(in_window.any()):
            continue
        prev_real = torch.where(~in_window, index, torch.full_like(index, -1)).cummax(dim=0).values
        prev_real = prev_real.clamp_min(0)
        next_candidates = torch.where(~in_window, index, torch.full_like(index, length))
        next_real = next_candidates.flip(0).cummin(dim=0).values.flip(0)
        hidden = in_window[None, :] & (index > prev_real)[None, :] & (rows >= next_real[None, :])
        visible[b] &= ~hidden
        if not causal_attn:
            opened = in_window[None, :] & (rows > prev_real[None, :]) & (rows < index[None, :])
            visible[b] |= opened
    return visible
