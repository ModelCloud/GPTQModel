# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import math

import torch
from torch import nn


class TokenPositions(nn.Module):
    """Fairseq sinusoidal positions used by TrOCR checkpoints with fixed embeddings."""

    def __init__(self, width, padding_idx):
        super().__init__()
        self.width = width
        self.padding_idx = padding_idx

    def forward(self, ids, cache_length):
        mask = ids.ne(self.padding_idx)
        indices = (mask.cumsum(dim=1) + cache_length) * mask
        half = self.width // 2
        freqs = torch.arange(half, device=ids.device, dtype=torch.float32)
        phases = (indices + self.padding_idx).unsqueeze(-1) * (-math.log(10000) * freqs / (half - 1)).exp()
        result = torch.cat([phases.sin(), phases.cos()], -1) * mask.unsqueeze(-1)
        return nn.functional.pad(result, (0, self.width % 2))
