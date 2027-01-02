# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint partition arithmetic, independent of distributed rank ownership."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def dense_projection(*args, **kwargs):
    layer = nn.Linear(*args, **kwargs)
    layer.partitionable_weight = True
    return layer


@dataclass(frozen=True, slots=True)
class ProjectionPolicy:
    parts: int = 1
    input_divisor: float = 1.0

    def columns(self, module, x):
        if self.input_divisor != 1:
            x = x / self.input_divisor
        if self.parts == 1 or not getattr(module, "partitionable_weight", False):
            return module(x)
        return torch.cat([F.linear(x, w) for w in module.weight.chunk(self.parts, 0)], -1)

    def rows(self, module, x):
        if self.parts == 1 or not getattr(module, "partitionable_weight", False):
            return module(x)
        return sum(F.linear(part, w) for part, w in zip(
            x.chunk(self.parts, -1), module.weight.chunk(self.parts, 1), strict=True,
        ))
