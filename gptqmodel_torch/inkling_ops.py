# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch-only operations shared by the original Inkling ports."""

import math
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .llama_layers import LlamaRMSNorm
from .mamba import causal_depthwise


class InklingRelativeLogits(nn.Module):
    def __init__(self, channels, extent):
        super().__init__()
        self.proj = nn.Parameter(torch.empty(channels, extent))
        self.rel_extent = extent

    def forward(self, relative, distance):
        logits = (relative @ self.proj).transpose(1, 2)
        rows = distance.clamp(0, self.rel_extent - 1).expand(*logits.shape[:2], -1, -1)
        return logits.gather(-1, rows).masked_fill((distance < 0) | (distance >= self.rel_extent), 0)


class InklingShortResidual(nn.Module):
    def __init__(self, channels, kernel, layer, slot):
        super().__init__()
        self.layer, self.slot = layer, slot
        self.conv1d = nn.Conv1d(channels, channels, kernel, padding=kernel - 1, groups=channels, bias=False)

    def forward(self, hidden, padding, cache, *, layer=None):
        signal = hidden if padding is None else hidden * padding
        signal = signal.transpose(1, 2).to(self.conv1d.weight.dtype)
        length = signal.size(-1)
        layer = self.layer if layer is None else layer
        if cache is not None:
            signal = cache.update_conv_state(signal, layer, self.slot, conv_kernel_size=self.conv1d.kernel_size[0])
        update = causal_depthwise(self.conv1d, signal, None, layer)[..., -length:]
        return (update.to(hidden.dtype) + hidden.transpose(1, 2)).transpose(1, 2)

class InklingRouter(nn.Module):
    def __init__(self, width, count, shared, top_k, scale):
        super().__init__()
        self.num_experts, self.n_shared_experts = count, shared
        self.n_total_experts = count + shared
        self.hidden_dim = width
        self.top_k, self.route_scale = top_k, scale
        self.weight = nn.Parameter(torch.empty(self.n_total_experts, width))
        self.global_scale = nn.Parameter(torch.ones(1))
        self.register_buffer("e_score_correction_bias", torch.zeros(count))

    def forward(self, hidden):
        tokens = hidden.reshape(-1, self.hidden_dim)
        device = tokens.device.type
        with torch.autocast(device, enabled=False) if torch.amp.is_autocast_available(device) else nullcontext():
            logits = F.linear(tokens.float(), self.weight.float())
        routed = logits[:, :self.num_experts]
        ids = (routed.sigmoid() + self.e_score_correction_bias).topk(self.top_k, sorted=False).indices
        picked = torch.cat((routed.gather(-1, ids), logits[:, self.num_experts:]), dim=-1)
        log_weights = F.logsigmoid(picked)
        weights = (log_weights - log_weights.logsumexp(-1, keepdim=True)).exp() * self.route_scale * self.global_scale
        weights = weights.to(hidden.dtype)
        return routed, weights[:, :self.top_k].contiguous(), ids, weights[:, self.top_k:].contiguous()


class InklingSharedProjection(nn.Module):
    def __init__(self, count, width, inner, activation):
        super().__init__()
        self.n_shared_experts = count
        self.gate_proj = nn.Parameter(torch.empty(count, inner, width))
        self.up_proj = nn.Parameter(torch.empty(count, inner, width))
        self.down_proj = nn.Parameter(torch.empty(count, width, inner))
        self.act_fn = ACT2FN[activation]

    def forward(self, hidden, weights):
        tokens = hidden.reshape(-1, hidden.size(-1)).expand(self.n_shared_experts, -1, -1)
        gate = self.act_fn(tokens.bmm(self.gate_proj.transpose(1, 2)))
        values = gate * tokens.bmm(self.up_proj.transpose(1, 2))
        if weights is not None and weights.numel():
            values = values * weights.reshape(-1, self.n_shared_experts).T.unsqueeze(-1)
        return values.bmm(self.down_proj.transpose(1, 2)).sum(0).reshape_as(hidden)


def _factors(size):
    factors = []
    for divisor in range(2, math.isqrt(size) + 1):
        while size % divisor == 0:
            factors.append(divisor)
            size //= divisor
    if size > 1:
        factors.append(size)
    return reversed(factors)


def inkling_patch_schedule(time, patch, stages, channels):
    scales = [(1, 1, channels)]
    side = 1
    for step in _factors(patch):
        side *= step
        scales.append((1, side, 64 * math.ceil(side * side * channels / 64)))
    length = 1
    for step in _factors(time):
        length *= step
        scales.append((length, side, 64 * length * side * side * channels))
    sizes = torch.tensor(scales, device="cpu")
    volumes = (sizes[:, 0] * sizes[:, 1].square()).float().log()
    target = torch.linspace(0, torch.tensor(channels * time * patch * patch, device="cpu").log(), stages + 1, device="cpu")
    nearest = (target[:, None] - volumes).abs().argmin(-1).tolist()
    return [scales[0], *(scales[i] for i in nearest[1:-1]), scales[-1]]


class _PatchProjection(nn.Module):
    def __init__(self, source, target, final_width):
        super().__init__()
        self.time = target[0] // source[0]
        self.side = target[1] // source[1]
        width = final_width or target[-1]
        self.projection = nn.Linear(source[-1] * self.time * self.side**2, width, bias=False)
        self.layer_norm = None if final_width else LlamaRMSNorm(width, 1e-6)

    def forward(self, pixels):
        batch, time, height, width, channels = pixels.shape
        t, s = self.time, self.side
        tiled = pixels.reshape(batch, time // t, t, height // s, s, width // s, s, channels)
        packed = tiled.permute(0, 1, 3, 5, 2, 4, 6, 7).flatten(4)
        hidden = self.projection(packed)
        return hidden if self.layer_norm is None else F.gelu(self.layer_norm(hidden))


def inkling_image_layers(width, channels, time, patch, depth):
    schedule = inkling_patch_schedule(time, patch, depth, channels)
    return nn.ModuleList(
        _PatchProjection(source, target, width if i == depth - 1 else None)
        for i, (source, target) in enumerate(zip(schedule, schedule[1:]))
    )


def inkling_image_features(layers, norm, pixels):
    hidden = pixels.to(layers[0].projection.weight)
    for projection in layers:
        hidden = projection(hidden)
    return norm(hidden)
