# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Blockwise LED attention with independently projected global queries."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class LEDAttnMask(NamedTuple):
    keep: torch.Tensor
    local: torch.Tensor
    global_indices: torch.Tensor
    global_keep: torch.Tensor
    rows: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    global_padding: int

    @classmethod
    def build(cls, keep, global_keep, window):
        rows, positions = global_keep.nonzero(as_tuple=True)
        width = int(global_keep.sum(-1).max()) if positions.numel() else 0
        slots = global_keep.cumsum(-1)[rows, positions] - 1
        global_indices = positions.new_zeros((keep.shape[0], width))
        global_indices[rows, slots] = positions
        valid_slots = torch.arange(width, device=keep.device) < global_keep.sum(-1, keepdim=True)
        return cls(keep, keep & ~global_keep, global_indices, valid_slots, rows, positions, slots, -keep.shape[1] % window)


class LEDAttn(nn.Module):
    def __init__(self, config, window, *, dropout=None):
        super().__init__()
        width = config.hidden_size
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.q_global = nn.Linear(width, width)
        self.k_global = nn.Linear(width, width)
        self.v_global = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.attn_heads = config.attn_heads
        self.head_dim = width // config.attn_heads
        self.scale = self.head_dim ** -0.5
        self.radius = window // 2
        self.dropout = config.attention_dropout if dropout is None else dropout

    def split_heads(self, state):
        return state.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

    def probabilities(self, q, k, visible):
        scores = q @ k.transpose(-1, -2)
        scores = scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
        probabilities = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
        probabilities = probabilities.masked_fill(~visible, 0)
        return F.dropout(probabilities, self.dropout, self.training)

    def attend_locally(self, q, k, v, mask, output_attentions):
        length = q.size(2)
        prefix = mask.global_indices.size(1)
        gather_global = mask.global_indices[:, None, :, None].expand(-1, self.attn_heads, -1, self.head_dim)
        global_k = k.gather(2, gather_global)
        global_v = v.gather(2, gather_global)
        positions = torch.arange(length, device=q.device)
        offsets = torch.arange(-self.radius, self.radius + 1, device=q.device)
        contexts, weights = [], []
        # Each tile shares one contiguous span expanded by the local radius.
        # A 16K source never constructs a pairwise [sequence, sequence] mask.
        block = min(128, self.radius)
        for begin in range(0, length, block):
            end = min(begin + block, length)
            first_key, last_key = max(0, begin - self.radius), min(length, end + self.radius)
            query_positions = positions[begin:end, None]
            band = (query_positions - positions[None, first_key:last_key]).abs() <= self.radius
            local_keys = band & mask.local[:, None, first_key:last_key]
            global_keys = mask.global_keep[:, None, :].expand(-1, end - begin, -1)
            allowed = torch.cat((global_keys, local_keys), dim=-1)
            visible = (allowed & mask.local[:, begin:end, None]).unsqueeze(1)
            key = torch.cat((global_k, k[:, :, first_key:last_key]), dim=2)
            value = torch.cat((global_v, v[:, :, first_key:last_key]), dim=2)
            probs = self.probabilities(q[:, :, begin:end], key, visible)
            contexts.append(probs @ value)
            if output_attentions:
                index = query_positions + offsets - first_key
                rows = probs[..., prefix:].gather(-1, index.clamp(0, last_key - first_key - 1).expand(
                    q.size(0), self.attn_heads, -1, -1
                ))
                rows = rows.masked_fill(~((index >= 0) & (index < last_key - first_key)), 0)
                weights.append(torch.cat((probs[..., :prefix], rows), dim=-1))
        return torch.cat(contexts, dim=2), torch.cat(weights, dim=2) if output_attentions else None

    def forward(self, hidden_states, attention_mask, *, output_attentions=False, **kwargs):
        mask = attention_mask
        q = self.split_heads(self.q(hidden_states)) * self.scale
        k = self.split_heads(self.k(hidden_states))
        v = self.split_heads(self.v(hidden_states))
        context, weights = self.attend_locally(q, k, v, mask, output_attentions)
        global_weights = None
        if mask.positions.numel():
            indices = mask.global_indices[..., None].expand(-1, -1, hidden_states.size(-1))
            global_q = self.split_heads(self.q_global(hidden_states.gather(1, indices))) * self.scale
            global_k = self.split_heads(self.k_global(hidden_states))
            global_v = self.split_heads(self.v_global(hidden_states))
            allowed = mask.global_keep[:, None, :, None] & mask.keep[:, None, None, :]
            probs = self.probabilities(global_q, global_k, allowed)
            global_context = probs @ global_v
            context[mask.rows, :, mask.positions] = global_context[mask.rows, :, mask.slots]
            if output_attentions:
                reported = F.pad(probs, (0, mask.global_padding))
                reported = reported.masked_fill(~mask.global_keep[:, None, :, None], 1 / reported.size(-1))
                global_weights = reported.transpose(2, 3)
        return self.out(context.transpose(1, 2).reshape_as(hidden_states)), weights, global_weights
