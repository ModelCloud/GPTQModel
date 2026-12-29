# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Grouped gated normalization and chunked state-space duality scan for Mamba2 mixers."""

import torch
from torch.nn import functional as F


def gated_rms_norm(
    hidden_states, gate, weight, group_size, epsilon, *, norm_before_gate=False, round_before_weight=False
):
    x = hidden_states.float()
    if gate is not None and not norm_before_gate:
        x = x * F.silu(gate.float())
    grouped = x.unflatten(-1, (-1, group_size))
    normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + epsilon)
    flattened = normalized.flatten(-2)
    if round_before_weight:
        flattened = flattened.to(hidden_states.dtype)
    result = weight * flattened
    if gate is not None and norm_before_gate:
        result = result * F.silu(gate.float())
    return result.to(hidden_states.dtype)


def segment_sum(x):
    length = x.size(-1)
    tiled = x.unsqueeze(-1).expand(*x.shape, length)
    triangle = torch.ones((length, length), dtype=torch.bool, device=x.device)
    sums = tiled.masked_fill(~triangle.tril(-1), 0).cumsum(-2)
    return sums.masked_fill(~triangle.tril(), -torch.inf)


def chunk_scan(x, dt, a, b, c, direct, chunk_size, previous=None):
    batch, length, heads, dim = x.shape
    pad = -length % chunk_size

    def chunks(value):
        if pad:
            zeros = value.new_zeros(batch, pad, *value.shape[2:])
            value = torch.cat((value, zeros), dim=1)
        return value.unflatten(1, (-1, chunk_size))

    scaled = chunks(x * dt.unsqueeze(-1))
    rates = chunks(dt * a).permute(0, 3, 1, 2)
    totals = rates.cumsum(-1)
    b, c = chunks(b), chunks(c)
    mixing = torch.einsum("bcthn,bcshn->bctsh", c, b)
    mixing = mixing * segment_sum(rates).exp().permute(0, 2, 3, 4, 1)
    within = torch.einsum("bctsh,bcshp->bcthp", mixing, scaled)
    rest = (totals[..., -1:] - totals).exp().permute(0, 2, 3, 1)
    entering = torch.einsum("bcthp,bcthn->bchpn", scaled, b * rest.unsqueeze(-1))
    carry = torch.zeros_like(entering[:, 0]) if previous is None else previous
    cross = []
    for i in range(entering.shape[1]):
        cross.append(carry)
        carry = carry * totals[:, :, i, -1].exp()[:, :, None, None] + entering[:, i]
    cross = torch.stack(cross, 1)
    propagated = torch.einsum("bcthn,bchpn->bcthp", c, cross) * totals.exp().permute(0, 2, 3, 1).unsqueeze(-1)
    return (within + propagated).flatten(1, 2)[:, :length] + x * direct[:, None], carry


def selective_scan(
    x, b, c, dt, dt_bias, a_log, direct, heads, head_dim, groups, time_step_limit, chunk_size, previous
):
    batch, length = x.shape[:2]
    x = x.reshape(batch, length, heads, head_dim).float()
    b, c = (v.reshape(batch, length, groups, -1).repeat_interleave(heads // groups, 2).float() for v in (b, c))
    dt = F.softplus(dt.float() + dt_bias.float()).clamp(*time_step_limit)
    a = -a_log.float().exp()
    if previous is not None and length == 1:
        decay = (dt[:, 0] * a).exp()
        drive = dt[:, 0, :, None, None] * b[:, 0, :, None, :] * x[:, 0, :, :, None]
        state = previous * decay[:, :, None, None] + drive
        y = (state * c[:, 0, :, None, :]).sum(-1).unsqueeze(1) + x * direct[:, None]
    else:
        y, state = chunk_scan(x, dt, a, b, c, direct, chunk_size, previous)
    return y, state
