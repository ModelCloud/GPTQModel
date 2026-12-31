# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch


def fp64_dynamic_activation_reference(permuted, bounds, bits):
    """Apply the dynamic grid to FP32 inputs in cluster order using FP64 math."""
    values = permuted.to(torch.float64)
    out = torch.empty_like(values)
    edges = bounds.tolist()
    midpoint = 1 << (bits - 1)
    for start, stop in zip(edges[:-1], edges[1:]):
        segment = values[:, start:stop]
        low = segment.amin(dim=1, keepdim=True)
        high = segment.amax(dim=1, keepdim=True)
        # Widening the endpoints keeps full spans and sums finite.
        span_scale = (high - low) / (2 * midpoint)
        center = (low + high) * 0.5
        offset_scale = center.abs() / (10000.0 * 0.999)
        constant_scale = low.abs().clamp_min(1e-4) / midpoint
        scale = torch.where(low == high, constant_scale, torch.maximum(span_scale, offset_scale))
        scale = scale.clamp_min(1e-4)
        zero = -torch.round(center / scale)
        codes = (torch.round(segment / scale) + zero).clamp(-midpoint, midpoint - 1)
        out[:, start:stop] = scale * (codes - zero)
    limit = torch.finfo(torch.float32).max
    return out.clamp(-limit, limit).to(torch.float32)
