# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Window geometry and decomposed position biases for SAM-style vision attention."""

import torch
from torch.nn import functional as F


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


def decomposed_relative_position(query, rel_pos_h, rel_pos_w, q_size, k_size):
    h, w = q_size
    patches = query.reshape(-1, h, w, query.size(-1))
    rh = _relative_position_table(h, k_size[0], rel_pos_h)
    rw = _relative_position_table(w, k_size[1], rel_pos_w)
    y = torch.einsum("bhwd,hkd->bhwk", patches, rh)
    x = torch.einsum("bhwd,wkd->bhwk", patches, rw)
    return (y[..., None] + x[..., None, :]).reshape(-1, h * w, k_size[0] * k_size[1])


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
