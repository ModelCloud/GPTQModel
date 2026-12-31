# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Alternating LPCD with direct projection onto the fitted GPTQ grids."""

import math
from dataclasses import dataclass

import torch

from gptqmodel_torch.nn import rotate_adjacent_pairs, rotate_half


_LPCD_CODE_CHUNK_ELEMENTS = 4 * 1024 * 1024
_LPCD_ATTN_CHUNK_ELEMENTS = 2 * 1024 * 1024


def _weight_row_chunks(tensor, elements):
    rows = tensor.shape[0]
    if rows == 0:
        return
    per_row = max(1, tensor.numel() // rows)
    step = max(1, int(elements) // per_row)
    for start in range(0, rows, step):
        yield slice(start, min(start + step, rows))


def _attn_query_chunks(heads, keys, queries, elements):
    per_query = max(1, heads * keys)
    step = max(1, int(elements) // per_query)
    for start in range(0, queries, step):
        yield slice(start, min(start + step, queries))


def _attn_query_slice(tensor, rows):
    if tensor.ndim not in (2, 3):
        raise ValueError("LPCD attention masks must be token-major or head-major tensors.")
    # Key-only masks and biases broadcast across every query chunk.
    return tensor if tensor.shape[-2] == 1 else tensor[..., rows, :]


def _grid_codes(weight, scales, zeros, max_code):
    codes = torch.div(weight, scales)
    codes.round_()
    dtype = torch.promote_types(codes.dtype, zeros.dtype)
    if codes.dtype != dtype:
        codes = codes.to(dtype)
    codes.add_(zeros)
    codes.clamp_(0, max_code)
    return codes


def _grid_from_codes(codes, scales, zeros):
    values = torch.sub(codes, zeros)
    dtype = torch.promote_types(values.dtype, scales.dtype)
    if values.dtype != dtype:
        values = values.to(dtype)
    values.mul_(scales)
    return values


def _candidate_weight(source, grid, offset, fraction, base_codes=None):
    chunks = list(_weight_row_chunks(source, _LPCD_CODE_CHUNK_ELEMENTS))
    if len(chunks) == 1:
        rows = chunks[0]
        scales, zeros = grid.scales[rows], grid.zeros[rows]
        relaxed = offset[rows] * scales
        candidate_codes = _grid_codes(
            source[rows] + fraction * relaxed, scales, zeros, grid.max_code,
        )
        if base_codes is None:
            base_codes = _grid_codes(source[rows], scales, zeros, grid.max_code)
        if torch.equal(candidate_codes, base_codes):
            return None
        return _grid_from_codes(candidate_codes, scales, zeros)
    candidate = torch.empty_like(source)
    differs = False
    for rows in chunks:
        scales, zeros = grid.scales[rows], grid.zeros[rows]
        relaxed = offset[rows] * scales
        candidate_codes = _grid_codes(
            source[rows] + fraction * relaxed, scales, zeros, grid.max_code,
        )
        candidate[rows] = _grid_from_codes(candidate_codes, scales, zeros)
        if not differs:
            base_codes = _grid_codes(source[rows], scales, zeros, grid.max_code)
            differs = not torch.equal(candidate_codes, base_codes)
    return candidate if differs else None


class _MaskedSquaredError(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query_heads, key_heads, target, selected, scaling, count):
        prediction = attn_logits(query_heads, key_heads, scaling)
        diff = prediction.sub_(target)
        diff.masked_fill_(~selected, 0.0)
        ctx.save_for_backward(diff, query_heads, key_heads)
        ctx.scaling = scaling
        ctx.count = count
        errors = diff.square()
        return errors.sum() / count

    @staticmethod
    def backward(ctx, grad_output):
        diff, query_heads, key_heads = ctx.saved_tensors
        scale = grad_output / ctx.count
        grad_scores = diff * 2.0
        grad_scores.mul_(scale).mul_(ctx.scaling)
        grad_query = grad_scores @ key_heads
        grad_key = grad_scores.transpose(-2, -1) @ query_heads
        return grad_query, grad_key, None, None, None, None


def attn_masked_squared_error(query_heads, key_heads, target, selected, scaling, count):
    """Mean squared masked attention error with bounded autograd scratch."""

    return _MaskedSquaredError.apply(
        query_heads, key_heads, target, selected, scaling, count,
    )


@dataclass(frozen=True)
class GPTQGrid:
    scales: torch.Tensor
    zeros: torch.Tensor
    max_code: int

    def codes(self, weight):
        return _grid_codes(weight, self.scales, self.zeros, self.max_code)

    def from_codes(self, codes):
        return _grid_from_codes(codes, self.scales, self.zeros)

    def project(self, weight):
        return self.from_codes(self.codes(weight))


def alternating_projection(weights, grids, names, losses, config):
    """Update one weight block at a time and retain feasible improvements."""

    def objective():
        return torch.stack([loss(weights) for loss in losses]).mean()

    with torch.no_grad():
        initial = best = float(objective())
    if not math.isfinite(initial):
        raise ValueError("Alternating LPCD received a non-finite reference objective.")

    accepted = set()
    for _ in range(config.alt_steps):
        for name in names:
            source = weights[name]
            grid = grids[name]
            # A unit step represents one grid interval. This keeps the search
            # scale consistent across groups and between different bit widths.
            offset = torch.zeros_like(source, requires_grad=True)
            optimizer = torch.optim.Adam([offset], lr=config.gd_base_lr * config.perccorr)
            for _ in range(config.gd_steps):
                optimizer.zero_grad(set_to_none=True)
                for loss in losses:
                    # Rebuild the small coordinate expression so each sample's
                    # activation graph can be released as soon as it backprops.
                    weights[name] = None
                    weights[name] = source + offset * grid.scales
                    (loss(weights) / len(losses)).backward()
                weights[name] = source
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            del optimizer
            weights[name] = source
            with torch.no_grad():
                current_codes = (
                    grid.codes(source)
                    if source.numel() <= _LPCD_CODE_CHUNK_ELEMENTS else None
                )
                candidate = None
                for fraction in (1.0, 0.5, 0.25):
                    candidate = _candidate_weight(
                        source, grid, offset, fraction, current_codes,
                    )
                    if candidate is None:
                        continue
                    weights[name] = candidate
                    loss = float(objective())
                    if loss < best:
                        source, best = candidate, loss
                        accepted.add(name)
                        break
                current_codes = None
                del offset
                candidate = None
                weights[name] = source
    return accepted, initial, best


def _attn_rotate(projected, cosine, sine, head_dim, norm, *, norm_layout, interleaved):
    if norm is not None and norm_layout == "flat":
        projected = norm(projected)
    heads = projected.reshape(projected.shape[0], -1, head_dim)
    if norm is not None and norm_layout == "tokens_heads":
        heads = norm(heads)
    heads = heads.transpose(0, 1)
    if norm is not None and norm_layout == "heads_tokens":
        heads = norm(heads.unsqueeze(0)).squeeze(0)
    if cosine is None:
        return heads
    width = cosine.shape[-1]
    rope, tail = heads[..., :width], heads[..., width:]
    rotate_channels = rotate_adjacent_pairs if interleaved else rotate_half
    return torch.cat((rope * cosine + rotate_channels(rope) * sine, tail), dim=-1)


def attn_heads(
    query, key, cosine, sine, head_dim, q_norm=None, k_norm=None, *,
    norm_layout="tokens_heads", interleaved=False, scale_queries=None, positions=None,
):
    """Rotate Q/K projections and expand key heads for grouped-query attention."""

    query = _attn_rotate(query, cosine, sine, head_dim, q_norm,
                         norm_layout=norm_layout, interleaved=interleaved)
    if scale_queries is not None:
        position_ids = positions.unsqueeze(0) if positions is not None else None
        query = scale_queries(query.unsqueeze(0), position_ids).squeeze(0)
    key = _attn_rotate(key, cosine, sine, head_dim, k_norm,
                       norm_layout=norm_layout, interleaved=interleaved)
    key = key.repeat_interleave(query.shape[0] // key.shape[0], dim=0)
    return query, key


def attn_logits(query_heads, key_heads, scaling, softcap=None, *, rows=slice(None)):
    """Scaled attention logits over a bounded query-row slice."""

    scores = query_heads[:, rows, :] @ key_heads.transpose(-2, -1)
    scores.mul_(scaling)
    if softcap is not None:
        scores.div_(softcap)
        scores.tanh_()
        scores = scores * softcap
    return scores


def attn_scores(
    query, key, cosine, sine, head_dim, scaling, q_norm=None, k_norm=None, *,
    norm_layout="tokens_heads", interleaved=False, scale_queries=None, positions=None,
):
    """Scaled GQA logits including the native normalization and rotary layout."""

    query, key = attn_heads(
        query, key, cosine, sine, head_dim,
        q_norm, k_norm, norm_layout=norm_layout, interleaved=interleaved,
        scale_queries=scale_queries, positions=positions,
    )
    return attn_logits(query, key, scaling)


def attn_probabilities(scores, allowed, bias, *, consume=False):
    if (
        scores.ndim != 3
        or not isinstance(bias, torch.Tensor)
        or bias.ndim not in (2, 3)
        or allowed.ndim not in (2, 3)
    ):
        logits = (scores + bias).masked_fill(~allowed, -torch.inf)
        # Left padding can leave an entire query row masked.
        probabilities = torch.where(
            allowed.any(dim=-1, keepdim=True), logits, 0.0,
        ).softmax(-1)
        return probabilities.masked_fill(~allowed, 0.0)
    dtype = torch.promote_types(scores.dtype, bias.dtype)
    logits = scores if consume and scores.dtype == dtype else scores.clone()
    if logits.dtype != dtype:
        logits = logits.to(dtype)
    heads, queries, keys = logits.shape
    single_chunk = queries <= max(1, int(_LPCD_ATTN_CHUNK_ELEMENTS) // max(1, heads * keys))
    if single_chunk:
        allowed_rows = _attn_query_slice(allowed, slice(0, queries))
        logits.add_(_attn_query_slice(bias, slice(0, queries)))
        logits.masked_fill_(~allowed_rows, -torch.inf)
        logits.masked_fill_(~allowed_rows.any(dim=-1, keepdim=True), 0.0)
        probabilities = logits.softmax(-1)
        probabilities.masked_fill_(~allowed_rows, 0.0)
        return probabilities
    for rows in _attn_query_chunks(heads, keys, queries, _LPCD_ATTN_CHUNK_ELEMENTS):
        block = logits[:, rows, :]
        allowed_rows = _attn_query_slice(allowed, rows)
        block.add_(_attn_query_slice(bias, rows))
        block.masked_fill_(~allowed_rows, -torch.inf)
        # Left padding can leave an entire query row masked.
        block.masked_fill_(~allowed_rows.any(dim=-1, keepdim=True), 0.0)
        probabilities = block.softmax(-1)
        probabilities.masked_fill_(~allowed_rows, 0.0)
        logits[:, rows, :] = probabilities
    return logits


def attn_context(probabilities, value, head_dim):
    """Apply fixed attention probabilities to the current V projection."""
    value = value.reshape(value.shape[0], -1, head_dim).transpose(0, 1)
    value = value.repeat_interleave(probabilities.shape[0] // value.shape[0], dim=0)
    return (probabilities @ value).transpose(0, 1).flatten(1)
