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


_ATTENTION_CHUNK_ELEMENTS = 2 * 1024 * 1024


def decomposed_relative_position_terms(query, rel_pos_h, rel_pos_w, q_size, k_size):
    h, w = q_size
    patches = query.reshape(-1, h, w, query.size(-1))
    rh = _relative_position_table(h, k_size[0], rel_pos_h)
    rw = _relative_position_table(w, k_size[1], rel_pos_w)
    y = torch.einsum("bhwd,hkd->bhwk", patches, rh).reshape(-1, h * w, k_size[0])
    x = torch.einsum("bhwd,wkd->bhwk", patches, rw).reshape(-1, h * w, k_size[1])
    return y, x


def decomposed_relative_position(query, rel_pos_h, rel_pos_w, q_size, k_size):
    h, w = q_size
    y, x = decomposed_relative_position_terms(query, rel_pos_h, rel_pos_w, q_size, k_size)
    return (y[..., None] + x[..., None, :]).reshape(-1, h * w, k_size[0] * k_size[1])


def decomposed_relative_position_attention(
    query,
    key,
    value,
    *,
    batch,
    heads,
    grid,
    scaling,
    rel_pos_h=None,
    rel_pos_w=None,
    dropout_p=0.0,
    training=False,
    softmax_dtype=None,
    use_sdpa=False,
    return_weights=False,
):
    bh, cells, head_dim = query.shape
    if cells == 0:
        empty_weights = query.new_empty(bh, 0, 0) if return_weights else None
        return query.new_empty(bh, 0, head_dim), empty_weights

    if (rel_pos_h is None) != (rel_pos_w is None):
        raise ValueError("rel_pos_h and rel_pos_w must both be provided or both be None")
    has_rel_pos = rel_pos_h is not None
    if return_weights:
        scores = (query * scaling) @ key.transpose(-1, -2)
        if has_rel_pos:
            scores = scores + decomposed_relative_position(query, rel_pos_h, rel_pos_w, grid, grid)
        if softmax_dtype is None:
            weights = scores.softmax(-1)
        else:
            weights = F.softmax(scores, dim=-1, dtype=softmax_dtype).to(query.dtype)
        return F.dropout(weights, p=dropout_p, training=training) @ value, weights

    sdpa_dropout = dropout_p if training else 0.0
    if use_sdpa and not has_rel_pos:
        out = F.scaled_dot_product_attention(
            query.reshape(batch, heads, cells, head_dim),
            key.reshape(batch, heads, cells, head_dim),
            value.reshape(batch, heads, cells, head_dim),
            attn_mask=None,
            dropout_p=sdpa_dropout,
            scale=scaling,
        )
        return out.reshape(bh, cells, head_dim), None

    y_term, x_term = (
        decomposed_relative_position_terms(query, rel_pos_h, rel_pos_w, grid, grid)
        if has_rel_pos
        else (None, None)
    )
    chunk = max(1, min(cells, _ATTENTION_CHUNK_ELEMENTS // max(1, bh * cells)))
    key_t = None if use_sdpa else key.transpose(-1, -2)
    if use_sdpa:
        q_4d = query.reshape(batch, heads, cells, head_dim)
        k_4d = key.reshape(batch, heads, cells, head_dim)
        v_4d = value.reshape(batch, heads, cells, head_dim)

    outputs = []
    for start in range(0, cells, chunk):
        end = min(start + chunk, cells)
        bias_chunk = None
        if has_rel_pos:
            bias_shape = (batch, heads, end - start, cells) if use_sdpa else (bh, end - start, cells)
            bias_chunk = (y_term[:, start:end, :, None] + x_term[:, start:end, None, :]).reshape(bias_shape)
        if use_sdpa:
            out_chunk = F.scaled_dot_product_attention(
                q_4d[:, :, start:end],
                k_4d,
                v_4d,
                attn_mask=bias_chunk,
                dropout_p=sdpa_dropout,
                scale=scaling,
            ).reshape(bh, end - start, head_dim)
        else:
            scores = (query[:, start:end] * scaling) @ key_t
            if bias_chunk is not None:
                scores = scores + bias_chunk
            if softmax_dtype is None:
                weights = scores.softmax(-1)
            else:
                weights = F.softmax(scores, dim=-1, dtype=softmax_dtype).to(query.dtype)
            out_chunk = F.dropout(weights, p=dropout_p, training=training) @ value
        outputs.append(out_chunk)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1), None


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
