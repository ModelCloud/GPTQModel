# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SparseMixer routing and rotary scaling shared by native and packed PhiMoE."""

import torch
from torch.nn import functional as F

from .nn import rotary_cos_sin


class PhimoeMultiplier(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, multiplier, selected_experts, masked_gates, mask_for_one):
        ctx.save_for_backward(multiplier, selected_experts, masked_gates)
        return multiplier * mask_for_one

    @staticmethod
    def backward(ctx, grad_at_output):
        weights, selected, probabilities = ctx.saved_tensors
        scale = weights * grad_at_output
        grad = -probabilities * scale
        grad.scatter_add_(1, selected, scale)
        return grad, None, None, None, None


def sparsemixer(scores, jitter_eps, training, top_k=2):
    remaining = scores
    weights, selections = [], []
    for slot in range(top_k):
        maximum, best = remaining.max(dim=-1, keepdim=True)
        difference = (maximum - remaining) / torch.maximum(remaining.abs(), maximum)
        allowed = remaining.masked_fill(difference > 2 * jitter_eps, -torch.inf)
        probabilities = F.softmax(allowed, dim=-1)
        if training:
            selected = (allowed - torch.empty_like(allowed).exponential_().log()).argmax(-1, keepdim=True)
            weight = probabilities.gather(1, selected)
            sample = torch.rand_like(weight)
            if slot:
                # SparseMixer redraws its midpoint sample after selecting the next expert.
                sample.uniform_()
            # SparseMixer chooses the midpoint from the rounded distribution.
            # In FP16/BF16 the largest logits can yield tied probabilities.
            winner = probabilities.argmax(dim=-1, keepdim=True)
            full = (selected == winner) | (sample > 0.75)
            weight = PhimoeMultiplier.apply(
                scores, weight, selected, probabilities, torch.where(full, 1.0, 0.3333).to(weight.dtype)
            )
        else:
            selected = best
            weight = probabilities.gather(1, selected)
        remaining = remaining.scatter(1, selected, -torch.inf)
        weights.append(weight)
        selections.append(selected)
    return torch.cat(weights, dim=-1), torch.cat(selections, dim=-1)


def longrope_tables(position_ids, inverse, dtype, original_length, short_scale, long_scale, *, independent_rows=False):
    # PhiMoE keeps the original inverse frequencies on both sides of the
    # context boundary. Its forward switches only the rotary amplitude.
    last = position_ids.amax(dim=-1)[:, None, None] if independent_rows else position_ids.max()
    scale = torch.where(last >= original_length, long_scale, short_scale)
    return rotary_cos_sin(position_ids, inverse, dtype, scale)
