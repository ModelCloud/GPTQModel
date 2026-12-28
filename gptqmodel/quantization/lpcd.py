# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Alternating LPCD with direct projection onto the fitted GPTQ grids."""

import math
from dataclasses import dataclass

import torch

from gptqmodel_torch.nn import rotate_adjacent_pairs, rotate_half


@dataclass(frozen=True)
class GPTQGrid:
    scales: torch.Tensor
    zeros: torch.Tensor
    max_code: int

    def codes(self, weight):
        return (torch.round(weight / self.scales) + self.zeros).clamp_(0, self.max_code)

    def from_codes(self, codes):
        return (codes - self.zeros) * self.scales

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
                    weights[name] = source + offset * grid.scales
                    (loss(weights) / len(losses)).backward()
                optimizer.step()
            with torch.no_grad():
                relaxed = offset * grid.scales
                current_codes = grid.codes(source)
                for fraction in (1.0, 0.5, 0.25):
                    candidate_codes = grid.codes(source + fraction * relaxed)
                    if torch.equal(candidate_codes, current_codes):
                        continue
                    weights[name] = grid.from_codes(candidate_codes)
                    loss = float(objective())
                    if loss < best:
                        source, best = weights[name], loss
                        accepted.add(name)
                        break
                weights[name] = source
    return accepted, initial, best


def attention_scores(
    query, key, cosine, sine, head_dim, scaling, q_norm=None, k_norm=None, *,
    norm_layout="tokens_heads", interleaved=False, scale_queries=None, positions=None,
):
    """Scaled GQA logits including the native normalization and rotary layout."""

    def rotate(projected, norm):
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

    query = rotate(query, q_norm)
    if scale_queries is not None:
        position_ids = positions.unsqueeze(0) if positions is not None else None
        query = scale_queries(query.unsqueeze(0), position_ids).squeeze(0)
    key = rotate(key, k_norm)
    key = key.repeat_interleave(query.shape[0] // key.shape[0], dim=0)
    return (query @ key.transpose(-2, -1)) * scaling


def attention_probabilities(scores, allowed, bias):
    logits = (scores + bias).masked_fill(~allowed, -torch.inf)
    # Left padding can leave an entire query row masked.
    probabilities = torch.where(allowed.any(dim=-1, keepdim=True), logits, 0.0).softmax(-1)
    return probabilities.masked_fill(~allowed, 0.0)


def attention_context(probabilities, value, head_dim):
    """Apply fixed attention probabilities to the current V projection."""
    value = value.reshape(value.shape[0], -1, head_dim).transpose(0, 1)
    value = value.repeat_interleave(probabilities.shape[0] // value.shape[0], dim=0)
    return (probabilities @ value).transpose(0, 1).flatten(1)
