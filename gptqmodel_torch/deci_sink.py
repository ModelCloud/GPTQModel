# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Attention masks and shifted-sink window updates for Nemotron-NAS."""

import torch

from .nn import apply_rotary


def rerotate(keys, cos, sin, sinks, window, count):
    """Shift retained key angles backward by the incoming chunk width."""
    old_cos, old_sin = cos[..., sinks + count : window, :].float(), sin[..., sinks + count : window, :].float()
    new_cos, new_sin = cos[..., sinks : window - count, :].float(), sin[..., sinks : window - count, :].float()
    return apply_rotary(
        keys,
        (old_cos * new_cos + old_sin * new_sin).to(keys.dtype),
        (old_cos * new_sin - old_sin * new_cos).to(keys.dtype),
    )


def shifted_update(prior, keys, values, tables, window, sinks):
    cos, sin = tables
    count = keys.size(-2)
    if prior is None:
        return keys.clone(), values.clone(), cos[..., :window, :].clone(), sin[..., :window, :].clone()
    old_k, old_v, old_cos, old_sin = prior
    if old_cos.size(-2) < window:
        old_cos = torch.cat((old_cos, cos), dim=-2)[..., :window, :]
        old_sin = torch.cat((old_sin, sin), dim=-2)[..., :window, :]
    if old_k.size(-2) + count < window:
        return torch.cat((old_k, keys), dim=-2), torch.cat((old_v, values), dim=-2), old_cos, old_sin
    if count >= window - sinks:
        raise ValueError("Shifted-sink continuation chunks must be smaller than window_length - num_sink_tokens")
    keep = window - sinks - count
    kept_k = rerotate(old_k[..., -keep:, :], old_cos, old_sin, sinks, window, count)
    return (
        torch.cat((old_k[..., :sinks, :], kept_k, keys), dim=-2),
        torch.cat((old_v[..., :sinks, :], old_v[..., -keep:, :], values), dim=-2),
        old_cos,
        old_sin,
    )


def nas_attention_mask(q, k, mask, window, sinks, unshifted, prefill_window):
    """Mask physical cache slots, including fixed sinks and compacted retained history."""
    shifted = sinks is not None and not unshifted
    length, keys = q.size(-2), k.size(-2)
    columns = torch.arange(keys, device=q.device)
    distance = columns[-length:, None] - columns
    allowed = distance >= 0
    if window is not None and (not shifted or prefill_window):
        allowed = allowed & (distance < window)
    sinks = sinks or 0
    additive = q.new_zeros((q.size(0), 1, length, keys)).masked_fill_(~allowed, torch.finfo(q.dtype).min)
    if mask is not None:
        if mask.ndim == 2:
            keep = mask
            if shifted and keep.size(-1) > keys:
                keep = torch.cat((keep[:, :sinks], keep[:, -(keys - sinks) :]), dim=-1)
            additive = additive.masked_fill(~keep[:, None, None, :keys].bool(), torch.finfo(q.dtype).min)
        elif mask.ndim == 4:
            additive = additive + mask[..., :length, :keys]
        else:
            raise ValueError("NAS attention_mask must be a 2-D keep mask or 4-D additive mask")
    if unshifted and sinks:
        additive[..., :sinks] = 0
    return additive
