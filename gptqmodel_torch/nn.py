# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parameter-free tensor operations shared by production and standalone decoders."""

import torch
from torch.nn import functional as F


CUDA_PROJECTION_TILE_ROWS = 8


def linear_with_checkpoint_bias(x, weight, bias):
    input_dtype = x.dtype
    output_shape = (*x.shape[:-1], weight.shape[0])
    dtype = torch.promote_types(input_dtype, weight.dtype)
    if bias is not None:
        dtype = torch.promote_types(dtype, bias.dtype)
        # The 2-D linear uses addmm even for strided batches. A separate
        # low-precision matmul can overflow before the bias is added.
        x = x.reshape(-1, x.shape[-1])
        bias = bias.to(dtype)
    with torch.autocast(x.device.type, enabled=False):
        output = F.linear(x.to(dtype), weight.to(dtype), bias)
    return output.to(input_dtype).reshape(output_shape)


def fixed_row_projection(x, project, rows):
    """Keep CUDA low-precision GEMM geometry independent of the token batch."""
    if not rows or x.device.type != "cuda" or x.dtype not in (torch.float16, torch.bfloat16) or not x.numel():
        return project(x)
    flat = x.reshape(-1, x.size(-1))
    total = flat.size(0)
    first_rows = min(rows, total)
    block = flat[:first_rows]
    if first_rows < rows:
        block = torch.nn.functional.pad(block, (0, 0, 0, rows - first_rows))
    first = project(block)[:first_rows]
    if total <= rows:
        return first.reshape(*x.shape[:-1], first.size(-1))
    result = first.new_empty((total, first.size(-1)))
    result[:first_rows].copy_(first)
    del first, block
    for start in range(first_rows, total, rows):
        count = min(rows, total - start)
        block = flat[start : start + count]
        if count < rows:
            block = torch.nn.functional.pad(block, (0, 0, 0, rows - count))
        chunk = project(block)[:count]
        result[start : start + count].copy_(chunk)
        del chunk, block
    return result.reshape(*x.shape[:-1], result.size(-1))


class FixedRowLinear(torch.nn.Linear):
    def forward(self, hidden):
        return fixed_row_projection(hidden, super().forward, CUDA_PROJECTION_TILE_ROWS)


def softcap_logits(logits, cap):
    return logits if cap is None else (logits / cap).tanh() * cap


def inverse_rms(values, eps):
    return torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)


def rms_norm(x, eps):
    """Normalize the last dimension in float32 and restore the input dtype."""
    values = x.float()
    return (values * inverse_rms(values, eps)).to(x.dtype)


def rms_norm_with_float32_gain(x, weight, eps):
    """Apply the gain before rounding normalized activations to their input dtype."""
    return (rms_norm(x.float(), eps) * weight).to(x.dtype)


def rotary_cos_sin(
    position_ids, inv_freq, dtype, scaling=1.0, *, interleaved=False, position_scale=None, phase_scale=None,
):
    """Build rotary tables for split-half or adjacent-pair channels."""
    positions = position_ids.float().unsqueeze(-1)
    if position_scale is not None:
        positions = positions * position_scale
    phase = positions * inv_freq.float()
    if phase_scale is not None:
        phase = phase * phase_scale
    angles = phase.repeat_interleave(2, dim=-1) if interleaved else torch.cat((phase, phase), dim=-1)
    cos, sin = angles.cos(), angles.sin()
    if not isinstance(scaling, (int, float)) or scaling != 1.0:
        cos, sin = cos * scaling, sin * scaling
    return cos.to(dtype), sin.to(dtype)


def sinusoidal_2d_positions(side, dim):
    """Build the reference [sin_col, cos_col, sin_row, cos_row] grid in float64."""
    if dim % 4:
        raise ValueError(f"position width must be divisible by four, got {dim}")
    quarter = dim // 4
    compute_dtype = torch.float32 if torch.empty(0).device.type == "mps" else torch.float64
    omega = torch.arange(quarter, dtype=compute_dtype) / quarter
    omega = 1.0 / 10000.0**omega
    grid = torch.arange(side, dtype=compute_dtype)
    grid_h, grid_w = torch.meshgrid(grid, grid, indexing="ij")
    emb_h = grid_h.flatten().outer(omega)
    emb_w = grid_w.flatten().outer(omega)
    positions = torch.cat((emb_h.sin(), emb_h.cos(), emb_w.sin(), emb_w.cos()), dim=-1)
    return positions.roll(dim // 2, -1).to(torch.float32)


def longrope_tables(position_ids, last_position, width, config, dtype):
    """Apply the short or long wavelength factors for each request."""
    device = position_ids.device
    short, long = torch.tensor(config.factors, device=device, dtype=torch.float32)
    wavelength = torch.where(last_position >= config.original_length, long, short).unsqueeze(-2)
    powers = torch.arange(0, width, 2, device=device, dtype=torch.float32) / width
    inverse = (wavelength * config.theta ** powers).reciprocal()
    cos, sin = rotary_cos_sin(position_ids, inverse, dtype, config.scale)
    return cos.unsqueeze(1), sin.unsqueeze(1)


def rotate_pairs(x, sin, cos):
    """Rotate adjacent channels with one sine and cosine per pair."""
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


def rotate_adjacent_pairs(x):
    return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)


def rotate_at_midpoint(x):
    midpoint = x.shape[-1] // 2
    return torch.cat((-x[..., midpoint:], x[..., :midpoint]), dim=-1)


def rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def apply_midpoint_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return q * cos + rotate_at_midpoint(q) * sin, k * cos + rotate_at_midpoint(k) * sin


def apply_vision_midpoint_rotary(q, k, cos, sin):
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q32, k32 = q.float(), k.float()
    return (q32 * cos + rotate_at_midpoint(q32) * sin).to(q.dtype), (k32 * cos + rotate_at_midpoint(k32) * sin).to(k.dtype)


def apply_rotary(x, cos, sin):
    """Rotate split-half channels using broadcast-compatible cosine and sine tables."""
    return x * cos + rotate_half(x) * sin


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Rotate queries and keys with per-position split-half tables."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)


def apply_rotary_pos_emb_cast(q, k, cos, sin, unsqueeze_dim=1):
    """Apply rotary tables at their promoted precision and restore each input dtype."""
    query, key = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim)
    return query.to(q.dtype), key.to(k.dtype)


def apply_rotary_prefix(x, cos, sin, *, input_interleaved=False):
    """Rotate the prefix, converting adjacent-pair inputs to split-half layout when needed."""
    width = cos.size(-1)
    rotary = x[..., :width]
    if input_interleaved:
        rotary = rotary.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
    rotary = apply_rotary(rotary, cos, sin)
    return rotary if x.size(-1) == width else torch.cat((rotary, x[..., width:]), dim=-1)


def apply_partial_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Rotate the leading query and key channels covered by the tables."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return apply_rotary_prefix(q, cos, sin), apply_rotary_prefix(k, cos, sin)


def select_rotary_axes(table, widths):
    """Select successive positional axes for the requested rotary channel widths."""
    return torch.cat([chunk[i % table.size(0)] for i, chunk in enumerate(table.split(widths, dim=-1))], dim=-1)


def select_multimodal_rotary(table, sections):
    """Select temporal, height and width channels for both halves of split-half RoPE."""
    return select_rotary_axes(table, tuple(sections) * 2)


def stable_expert_indices(scores, top_k):
    """Break equal expert scores by ascending expert index."""
    order = scores.argsort(dim=-1, descending=True, stable=True)
    # A sliced view would pin the full permutation throughout expert execution.
    return order if top_k == scores.size(-1) else order[..., :top_k].clone()


def laguna_route(projection, correction_bias, top_k, softcap, normalize):
    """Apply the selection bias only to ranking, keeping the unbiased sigmoid weights."""
    logits = softcap_logits(projection.float(), softcap or None)
    scores = logits.sigmoid()
    indices = stable_expert_indices(scores + correction_bias, top_k)
    weights = scores.gather(-1, indices)
    if normalize:
        weights = weights / weights.sum(-1, keepdim=True)
    return logits, weights.to(projection.dtype), indices


def topk_softmax(logits, top_k, *, stable, dtype=None):
    """Normalize only selected logits. GPT-OSS keeps the projection dtype."""
    if stable:
        indices = stable_expert_indices(logits, top_k)
        selected = logits.gather(-1, indices)
    else:
        selected, indices = logits.topk(top_k, dim=-1)
    return selected.softmax(-1, dtype=dtype), indices


def softmax_expert_topk(logits, top_k, renormalize, *, stable=False):
    """Route tokens in FP32 with the architecture's expert tie ordering."""
    scores = logits.softmax(dim=-1, dtype=torch.float32)
    if stable:
        indices = stable_expert_indices(scores, top_k)
        weights = scores.gather(-1, indices)
    else:
        weights, indices = scores.topk(top_k, dim=-1)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights.to(logits.dtype), indices


def dbrx_topk(probabilities, top_k, norm_order):
    """Select DBRX expert weights and apply the configured p-norm."""
    weights, indices = probabilities.topk(top_k, dim=-1)
    if norm_order:
        weights = weights / weights.norm(p=norm_order, dim=-1, keepdim=True)
    return weights, indices


def scaled_embedding_ids(weight, scale, embeddings):
    """Recover exact token rows without allocating a vocabulary-by-sequence table."""
    scale = torch.as_tensor(scale, device=weight.device, dtype=weight.dtype)
    sorted_values, order = (weight[:, 0] * scale).sort(stable=True)
    values = embeddings[..., 0].contiguous().flatten()
    starts = torch.searchsorted(sorted_values, values).tolist()
    ends = torch.searchsorted(sorted_values, values, right=True).tolist()
    result = []
    for row, start, end in zip(embeddings.flatten(0, 1), starts, ends):
        candidates = order[start:end]
        matched = candidates[(weight[candidates] * scale == row).all(-1)]
        if not matched.numel():
            raise RuntimeError("Pass per_layer_inputs when using custom embeddings")
        result.append(matched[0])
    return torch.stack(result).reshape(embeddings.shape[:2])


def positions_from_nonpadding_ids(input_ids, padding_idx, past_length):
    """Assign nonpadding tokens sequential positions above the padding index."""
    valid = input_ids.ne(padding_idx)
    return (valid.cumsum(-1) + past_length) * valid + padding_idx
