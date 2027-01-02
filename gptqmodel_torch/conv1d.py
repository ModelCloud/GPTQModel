# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned GPT-2 ``Conv1D`` projection."""

from __future__ import annotations

from enum import Enum

import torch
from torch import nn


class ProjectionLayout(Enum):
    """Logical axes of a dense projection's two-dimensional weight."""

    OUTPUT_INPUT = "out_in"
    INPUT_OUTPUT = "in_out"

    @property
    def input_axis(self):
        return 0 if self is ProjectionLayout.INPUT_OUTPUT else 1


class Conv1D(nn.Module):
    """1-D projection with GPT-2's ``[in_features, out_features]`` weight layout."""

    projection_layout = ProjectionLayout.INPUT_OUTPUT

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


def projection_layout(module: object) -> ProjectionLayout:
    layout = getattr(module, "projection_layout", None)
    if layout is not None:
        if not isinstance(layout, ProjectionLayout):
            raise TypeError("projection_layout must be a ProjectionLayout")
        return layout

    # External Transformers modules do not carry our declaration. Restrict this
    # adapter to their GPT-2 ABI so similarly named modules keep their own layout.
    if isinstance(module, nn.Module) and any(
        base.__name__ == "Conv1D" for base in type(module).__mro__
    ):
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.ndim == 2 and getattr(module, "nf", None) == weight.shape[1]:
            return ProjectionLayout.INPUT_OUTPUT
    return ProjectionLayout.OUTPUT_INPUT


def is_conv1d(module: object) -> bool:
    """Whether the projection stores its input channels along the first axis."""
    return projection_layout(module) is ProjectionLayout.INPUT_OUTPUT


__all__ = ["Conv1D", "ProjectionLayout", "is_conv1d", "projection_layout"]
