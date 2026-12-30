# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Block-local attention over text and a learned global token stream."""

import torch
from torch import nn
from torch.nn import functional as F


class PegasusXGlobalLocalAttn(nn.Module):
    def __init__(self, width, heads, block_size, dropout):
        super().__init__()
        self.attn_heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim ** -0.5
        self.block_size = block_size
        self.dropout = nn.Dropout(dropout)
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def split_heads(self, states):
        return states.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2).contiguous()

    def split_blocks(self, projected):
        return projected.unflatten(2, (-1, self.block_size))

    def probabilities(self, scores, key_keep):
        # Each stream owns a fresh score tensor. Mask it before allocating
        # the probabilities so a second full block matrix is unnecessary.
        scores.masked_fill_(~key_keep, torch.finfo(scores.dtype).min)
        return self.dropout(scores.softmax(dim=-1))

    def forward(self, local_states, global_states, keep):
        # Shared projections preserve the common basis for the two streams.
        q, k, v = (self.split_heads(project(local_states)) for project in (self.q, self.k, self.v))
        global_q, global_k, global_v = (
            self.split_heads(project(global_states)) for project in (self.q, self.k, self.v)
        )
        q = q * self.scale
        global_q = global_q * self.scale
        global_count = global_states.shape[1]

        # The global stream sees all visible text plus every global token.
        global_scores = global_q @ torch.cat((global_k, k), dim=2).transpose(-1, -2)
        global_probs = self.probabilities(global_scores, F.pad(keep[:, None, None], (global_count, 0), value=True))
        del global_scores
        global_context = global_probs @ torch.cat((global_v, v), dim=2)

        # Each text query sees one local block and the global stream, so
        # score storage is linear in the source length at fixed block geometry.
        block_q, block_k, block_v = (self.split_blocks(projected) for projected in (q, k, v))
        scores = torch.cat((
            block_q @ global_k.transpose(-1, -2).unsqueeze(2),
            block_q @ block_k.transpose(-1, -2),
        ), dim=-1)
        block_keep = keep.unflatten(-1, (-1, self.block_size))
        local_probs = self.probabilities(scores, F.pad(block_keep[:, None, :, None], (global_count, 0), value=True))
        del scores
        global_part, block_part = local_probs.split((global_count, self.block_size), dim=-1)
        context = global_part @ global_v.unsqueeze(2) + block_part @ block_v

        local_output = self.out(context.flatten(2, 3).transpose(1, 2).reshape_as(local_states))
        global_output = self.out(global_context.transpose(1, 2).reshape_as(global_states))
        return local_output, global_output, {"global": global_probs, "local": local_probs}
