# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen vision-language operations shared by standalone and integrated models."""

import torch
from torch import nn

from .activations import ACT2FN


def timestamped_video_grids(grid):
    """Map each timestamp-delimited patch run in the prompt to its spatial grid."""
    if grid is None:
        return None
    frames = grid.repeat_interleave(grid[:, 0], dim=0)
    frames[:, 0] = 1
    return frames


def interleaved_multimodal_rotary(table, sections):
    width = table.size(-1) // 2
    axis = torch.zeros(width, dtype=torch.long, device=table.device)
    for i in (1, 2):
        axis[i : 3 * sections[i] : 3] = i
    channels = torch.arange(width * 2, device=table.device)
    return table.permute(1, 2, 0, 3)[..., axis.repeat(2), channels]


def merge_deepstack(x, deepstack):
    active = torch.stack([mask for mask, _ in deepstack.values()]).any(0)
    levels = []
    for representations in zip(*(levels for _, levels in deepstack.values()), strict=True):
        combined = x.new_empty((int(active.sum()), x.size(-1)))
        for (mask, _), values in zip(deepstack.values(), representations):
            combined[mask[active]] = values.to(x)
        levels.append(combined)
    return active, levels


def add_deepstack(x, layer, visual_pos_masks, deepstack_visual_embeds):
    if layer < len(deepstack_visual_embeds):
        x = x.clone()
        x[visual_pos_masks] += deepstack_visual_embeds[layer].to(x)
    return x


class Qwen3VLVisionPatchEmbed(nn.Module):
    def __init__(self, config):
        super().__init__()
        kernel = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.in_channels, config.hidden_size, kernel_size=kernel, stride=kernel)

    def forward(self, hidden_states):
        shape = (-1, self.proj.in_channels, *self.proj.kernel_size)
        return self.proj(hidden_states.reshape(shape).to(self.proj.weight.dtype)).flatten(1)


class Qwen3VLVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class Qwen3VLVisionPatchMerger(nn.Module):
    def __init__(self, config, use_postshuffle_norm=False):
        super().__init__()
        merged = config.hidden_size * config.spatial_merge_size**2
        self.norm = nn.LayerNorm(merged if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(merged, merged)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(merged, config.out_hidden_size)

    def forward(self, x):
        x = self.norm(x.reshape(-1, self.norm.normalized_shape[0]))
        return self.linear_fc2(self.act_fn(self.linear_fc1(x.reshape(-1, self.linear_fc1.in_features))))


class Qwen3OmniMoeVisionPatchMerger(nn.Module):
    def __init__(self, config, post=False):
        super().__init__()
        merged = config.hidden_size * config.spatial_merge_size**2
        self.ln_q = nn.LayerNorm(merged if post else config.hidden_size, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(merged, merged), nn.GELU(), nn.Linear(merged, config.out_hidden_size))

    def forward(self, x):
        x = self.ln_q(x.reshape(-1, self.ln_q.normalized_shape[0]))
        return self.mlp(x.reshape(-1, self.mlp[0].in_features))
