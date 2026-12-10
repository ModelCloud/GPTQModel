# SPDX-FileCopyrightText: 2024 Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: MIT
"""OpenVLA projection, prompt geometry and action-bin operations."""

import torch
from torch import nn


class PrismaticProjector(nn.Module):
    def __init__(self, fused, vision_dim, llm_dim):
        super().__init__()
        self.use_fused_vision_backbone = fused
        intermediate = 4 * vision_dim if fused else llm_dim
        self.fc1 = nn.Linear(vision_dim, intermediate)
        self.fc2 = nn.Linear(intermediate, llm_dim)
        self.act_fn1 = nn.GELU()
        if fused:
            self.fc3 = nn.Linear(llm_dim, llm_dim)
            self.act_fn2 = nn.GELU()

    def forward(self, patches):
        hidden = self.fc2(self.act_fn1(self.fc1(patches)))
        return self.fc3(self.act_fn2(hidden)) if self.use_fused_vision_backbone else hidden


def insert_visual_tokens(values, patches):
    return torch.cat((values[:, :1], patches, values[:, 1:]), dim=1)


def expand_visual_prompt(embeddings, features, attention_mask, position_ids):
    if embeddings.size(0) != features.size(0):
        raise ValueError("OpenVLA requires the same number of images and text rows")
    if attention_mask is not None:
        if attention_mask.shape != embeddings.shape[:2]:
            raise ValueError("OpenVLA prefill attention mask must match the text tokens")
        attention_mask = insert_visual_tokens(attention_mask, attention_mask.new_ones(features.shape[:2]))
    if position_ids is not None:
        width = features.size(1)
        patches = position_ids[:, :1] + torch.arange(1, width + 1, device=position_ids.device)
        position_ids = torch.cat((position_ids[:, :1], patches, position_ids[:, 1:] + width), dim=1)
    return insert_visual_tokens(embeddings, features), attention_mask, position_ids


def cached_visual_mask(attention_mask, cache, length):
    if attention_mask is None:
        return None
    expected = cache.get_seq_length() + length
    if attention_mask.ndim == 2:
        if attention_mask.size(1) == expected:
            return attention_mask
        patches = getattr(cache, "prismatic_patch_count", 0)
        if patches and attention_mask.size(1) + patches == expected:
            return insert_visual_tokens(attention_mask, attention_mask.new_ones((attention_mask.size(0), patches)))
    raise ValueError("OpenVLA cached attention mask does not match the cached sequence")


def action_stats(norm_stats, key):
    if not norm_stats:
        raise ValueError("OpenVLA checkpoint has no action normalization statistics")
    if key is None:
        if len(norm_stats) != 1:
            raise ValueError(f"Choose an unnorm_key from {list(norm_stats)}")
        key = next(iter(norm_stats))
    if key not in norm_stats:
        raise ValueError(f"Unknown unnorm_key {key!r}; choose from {list(norm_stats)}")
    return norm_stats[key]["action"]


def action_bounds(stats):
    low = torch.as_tensor(stats["q01"], dtype=torch.float64, device="cpu")
    high = torch.as_tensor(stats["q99"], dtype=torch.float64, device="cpu")
    mask = torch.as_tensor(stats.get("mask", torch.ones_like(low, dtype=torch.bool)), dtype=torch.bool, device="cpu")
    if low.ndim != 1 or not low.numel() or high.shape != low.shape or mask.shape != low.shape:
        raise ValueError("OpenVLA action normalization statistics have incompatible shapes")
    if not torch.isfinite(low).all() or not torch.isfinite(high).all() or (high < low).any():
        raise ValueError("OpenVLA action normalization statistics must be finite and ordered")
    return low, high, mask


def action_prompt(input_ids, attention_mask, vocab_size):
    if input_ids is None or input_ids.ndim != 2 or input_ids.size(0) != 1 or not input_ids.size(1):
        raise ValueError("OpenVLA predict_action requires one nonempty token row")
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError("OpenVLA prefill attention mask must match the text tokens")
    empty_token = 29871
    if vocab_size <= empty_token:
        raise ValueError("OpenVLA action prompts require Llama's empty token 29871")
    if input_ids[0, -1] != empty_token:
        input_ids = torch.cat((input_ids, input_ids.new_full((1, 1), empty_token)), dim=1)
        if attention_mask is not None:
            attention_mask = torch.cat((attention_mask, attention_mask.new_ones((1, 1))), dim=1)
    return input_ids, attention_mask


def action_bin_centers(count):
    if type(count) is not int or count < 2:
        raise ValueError("OpenVLA requires at least two action-bin edges")
    edges = torch.arange(count, dtype=torch.float64, device="cpu") * (2.0 / (count - 1)) - 1
    edges[-1] = 1
    return (edges[:-1] + edges[1:]) / 2


def unnormalize_action(tokens, centers, vocab_size, bounds):
    low, high, mask = bounds
    tokens = torch.as_tensor(tokens, device="cpu")
    if tokens.ndim != 1 or tokens.shape != low.shape or tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("OpenVLA requires one integer action token per normalization dimension")
    indices = (vocab_size - 1 - tokens).clamp(0, len(centers) - 1)
    normalized = centers[indices]
    return torch.where(mask, (normalized + 1) * (high - low) / 2 + low, normalized)
