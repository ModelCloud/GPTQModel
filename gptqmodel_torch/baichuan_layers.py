# Copyright 2023 Baichuan Inc. All Rights Reserved.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0; see the repository LICENSE.
"""Baichuan normalization, fused attention and rotary operations shared by both runtimes."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _get_interleave(n):
    """Upstream ALiBi slope order, including non-power-of-two head counts."""
    if math.log2(n).is_integer():
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [start * start**i for i in range(n)]
    closest = 2 ** math.floor(math.log2(n))
    return _get_interleave(closest) + _get_interleave(2 * closest)[0::2][:n - closest]


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.float().pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states


class RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim = config.hidden_size // config.attention_heads
        self.fp32_rope = config.normalize_lm_head
        self.max_position_embeddings = config.max_position_embeddings
        # Only Baichuan 1 owns this checkpoint tensor. Baichuan 2's frequencies
        # were unregistered runtime state; derive them on the input device.
        if not self.fp32_rope:
            self.register_buffer("inv_freq", self.frequencies())

    def frequencies(self, device=None):
        return 1.0 / (10000 ** (torch.arange(0, self.dim, 2, device=device).float() / self.dim))

    def forward(self, query, key, position_ids, seq_len):
        # Baichuan 1 builds its initial table in FP32 before a model.half()
        # cast. Its extension path instead uses inv_freq's current dtype.
        # Reproduce both without publishing a growing, shared tensor cache.
        initial_table = self.fp32_rope or seq_len <= self.max_position_embeddings
        inv_freq = self.frequencies(query.device) if initial_table else self.inv_freq.to(query.device)
        angles = position_ids.to(inv_freq.dtype).unsqueeze(-1) * inv_freq
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        cos, sin = angles.cos(), angles.sin()
        dtype = query.dtype
        if self.fp32_rope:
            query, key = query.float(), key.float()
        else:
            cos, sin = cos.to(dtype), sin.to(dtype)

        def rotate(x):
            left, right = x.chunk(2, dim=-1)
            return torch.cat((-right, left), dim=-1)

        return ((query * cos + rotate(query) * sin).to(dtype),
                (key * cos + rotate(key) * sin).to(dtype))


class Attention(nn.Module):
    def __init__(self, config, layer_idx, *, linear=nn.Linear):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.attention_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.fused_qkv = linear(config.hidden_size, 3 * config.hidden_size, bias=False)
        self.out = linear(config.hidden_size, config.hidden_size, bias=False)
        self.has_rotary = config.position_embedding_type == "rope"
        if self.has_rotary:
            self.rotary_emb = RotaryEmbedding(config)

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_values=None, output_attentions=False, use_cache=False, rotary_seq_len=None, **kwargs):
        batch, length, width = hidden_states.shape
        # Checkpoint rows are contiguous Q, K, V, each head-major (not QKV
        # interleaved per head, and not a Llama split-projection checkpoint).
        q, k, v = [x.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
                   for x in self.fused_qkv(hidden_states).chunk(3, dim=-1)]
        if self.has_rotary:
            if rotary_seq_len is None:
                past_length = past_key_values.get_seq_length(self.layer_idx) if past_key_values is not None else 0
                rotary_seq_len = past_length + length
            q, k = self.rotary_emb(q, k, position_ids, seq_len=rotary_seq_len)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            scores = (scores + attention_mask).clamp_min(torch.finfo(scores.dtype).min)
        # Original 7B computes softmax in FP32; 13B retains activation dtype.
        probs = F.softmax(scores, dim=-1, dtype=(torch.float32 if self.has_rotary else None)).to(q.dtype)
        output = torch.matmul(probs, v).transpose(1, 2).reshape(batch, length, width)
        return self.out(output), probs if output_attentions else None


def normalized_logits(hidden_states, weight):
    return F.linear(hidden_states, F.normalize(weight, dim=1))


class NormHead(nn.Linear):
    """Baichuan 2 normalized head without mutating checkpoint weights on use."""

    def forward(self, hidden_states):
        return normalized_logits(hidden_states, self.weight)


def document_mask(hidden, length, past, attention_mask, alibi):
    batch = hidden.size(0)
    total = past + length
    keys = torch.arange(total, device=hidden.device)
    keep = (keys <= keys[-length:, None])[None, None].expand(batch, 1, length, total)
    if attention_mask is None:
        return keep
    if attention_mask.ndim == 3 and attention_mask.shape == (batch, length, total):
        return keep & attention_mask[:, None].bool()
    if attention_mask.ndim != 2 or attention_mask.shape != (batch, total):
        raise ValueError("Baichuan attention_mask must be a 2D padding or 3D keep mask covering all keys")
    keep = keep & attention_mask[:, None, None, :].bool()
    if alibi:
        queries = attention_mask[:, None, past:, None]
        keep = keep & (queries > 0) & (queries == attention_mask[:, None, None, :])
    return keep


def attention_bias(hidden, keep, alibi_heads=None, *, relative_positions=None):
    mask = hidden.new_zeros(keep.shape)
    if alibi_heads is not None:
        slopes = hidden.new_tensor(_get_interleave(alibi_heads))
        offsets = torch.arange(keep.size(-1), device=hidden.device)[None, :]
        if relative_positions is not None:
            offsets = offsets - relative_positions[:, None]
        mask = mask + (slopes[:, None, None] * offsets).to(hidden.dtype)
    return mask.masked_fill(~keep, torch.finfo(hidden.dtype).min)
