# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import math

import torch
from torch import nn


class TokenPositions(nn.Module):
    """Additive Fairseq sinusoidal positions with padding-aware token indices."""

    def __init__(self, width, padding_idx):
        super().__init__()
        self.width = width
        self.padding_idx = padding_idx

    def forward(self, ids, cache_length):
        mask = ids.ne(self.padding_idx)
        indices = (mask.cumsum(dim=1) + cache_length) * mask + self.padding_idx
        return self._encode(indices) * mask.unsqueeze(-1)

    def from_embeddings(self, embeddings, cache_length):
        length = embeddings.size(1)
        indices = torch.arange(1, length + 1, device=embeddings.device) + self.padding_idx + cache_length
        return self._encode(indices.unsqueeze(0))

    def _encode(self, indices):
        half = self.width // 2
        frequencies = torch.exp(
            torch.arange(half, device=indices.device, dtype=torch.int64).float() * (-math.log(10000) / (half - 1))
        )
        phases = indices.float().unsqueeze(-1) * frequencies.unsqueeze(0)
        result = torch.cat([torch.sin(phases), torch.cos(phases)], -1)
        return nn.functional.pad(result, (0, self.width % 2))
