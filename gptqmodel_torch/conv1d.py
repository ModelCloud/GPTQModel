# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned GPT-2 ``Conv1D`` projection."""

from __future__ import annotations

import torch
from torch import nn


class Conv1D(nn.Module):
    """1-D projection with GPT-2's ``[in_features, out_features]`` weight layout."""

    def __init__(self, nf: int, nx: int):
        super().__init__()
        self.nf = nf
        self.nx = nx
        self.weight = nn.Parameter(torch.empty(nx, nf))
        self.bias = nn.Parameter(torch.zeros(nf))
        nn.init.normal_(self.weight, std=0.02)

    def __repr__(self) -> str:
        return f"Conv1D(nf={self.nf}, nx={self.nx})"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size_out = x.size()[:-1] + (self.nf,)
        x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        return x.view(size_out)


def is_conv1d(module: object) -> bool:
    """Detect GPT-2's transposed projection layout for external packing callers."""
    if isinstance(module, Conv1D):
        return True
    if not isinstance(module, nn.Module) or not any(base.__name__ == "Conv1D" for base in type(module).__mro__):
        return False
    weight = getattr(module, "weight", None)
    return isinstance(weight, torch.Tensor) and weight.ndim == 2 and getattr(module, "nf", None) == weight.shape[1]


__all__ = ["Conv1D", "is_conv1d"]
