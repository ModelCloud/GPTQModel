# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Window geometry and decomposed position biases for SAM-style vision attention."""

import torch
from torch.nn import functional as F

from .attention import _ATTENTION_SCORE_ELEMENTS


def _relative_position_table(q_size, k_size, rel_pos):
    size = 2 * max(q_size, k_size) - 1
    table = (
        rel_pos
        if size == rel_pos.size(0)
        else F.interpolate(rel_pos.T.unsqueeze(0), size=size, mode="linear", align_corners=False)[0].T
    )
    q = torch.arange(q_size, device=table.device) * max(k_size / q_size, 1.0)
    k = torch.arange(k_size, device=table.device) * max(q_size / k_size, 1.0)
    return table[(q[:, None] - k + (k_size - 1) * max(q_size / k_size, 1.0)).long()]


def _axis_offsets(query, rel_pos_h, rel_pos_w, q_size, k_size):
    h, w = q_size
    patches = query.reshape(-1, h, w, query.size(-1))
    rh = _relative_position_table(h, k_size[0], rel_pos_h)
    rw = _relative_position_table(w, k_size[1], rel_pos_w)
    y = torch.einsum("bhwd,hkd->bhwk", patches, rh)
    x = torch.einsum("bhwd,wkd->bhwk", patches, rw)
    return y.flatten(1, 2), x.flatten(1, 2)


def decomposed_relative_position(query, rel_pos_h, rel_pos_w, q_size, k_size):
    y, x = _axis_offsets(query, rel_pos_h, rel_pos_w, q_size, k_size)
    return (y.unsqueeze(-1) + x.unsqueeze(-2)).flatten(-2)


def grid_attention(projected, heads, rel_pos_h, rel_pos_w, *, dropout=0.0, output_attentions=False, sdpa=False):
    """Apply SAM-style attention over a projected image or batch of windows."""
    batch, height, width, channels = projected.shape
    count = height * width
    head_dim = channels // (3 * heads)
    q, k, v = projected.reshape(batch, count, 3, heads, head_dim).permute(2, 0, 3, 1, 4).unbind()
    # Keep the vertical and horizontal offsets separate until the current query
    # block needs them. A full relative bias would itself be quadratic.
    if rel_pos_h is not None:
        grid = (height, width)
        y, x = _axis_offsets(q, rel_pos_h, rel_pos_w, grid, grid)

    def attend(start, stop):
        tile = q[:, :, start:stop]
        bias = None
        if rel_pos_h is not None:
            bias = y[:, start:stop, :, None] + x[:, start:stop, None, :]
            bias = bias.reshape(batch, heads, stop - start, count)
        if sdpa:
            return F.scaled_dot_product_attention(tile, k, v, attn_mask=bias, dropout_p=dropout), None
        scores = (tile * (head_dim ** -0.5)) @ k.transpose(-1, -2)
        if bias is not None:
            scores.add_(bias)
            del bias
        probs = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
        context = F.dropout(probs, p=dropout) @ v
        return context, probs.flatten(0, 1) if output_attentions else None

    rows = max(1, _ATTENTION_SCORE_ELEMENTS // max(1, batch * heads * count))
    if rows >= count or (not sdpa and (output_attentions or dropout)):
        # Keep requested weights and preserve the training dropout draw.
        result, weights = attend(0, count)
    else:
        result = torch.empty_like(q)
        weights = None
        for start in range(0, count, rows):
            stop = min(count, start + rows)
            result[:, :, start:stop], _ = attend(start, stop)
    return result.transpose(1, 2).reshape(batch, height, width, heads * head_dim), weights


def partition_vision_windows(hidden_states, window_size):
    b, h, w, d = hidden_states.shape
    ph, pw = (-h) % window_size, (-w) % window_size
    padded = F.pad(hidden_states, (0, 0, 0, pw, 0, ph))
    tiles = padded.reshape(b, (h + ph) // window_size, window_size, (w + pw) // window_size, window_size, d)
    return tiles.transpose(2, 3).reshape(-1, window_size, window_size, d), (h + ph, w + pw)


def restore_vision_windows(windows, window_size, pad_height_width, height_width):
    hp, wp = pad_height_width
    h, w = height_width
    x = windows.reshape(-1, hp // window_size, wp // window_size, window_size, window_size, windows.size(-1))
    return x.transpose(2, 3).reshape(-1, hp, wp, windows.size(-1))[:, :h, :w]
