# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned GPT-2 ``Conv1D`` projection."""

from __future__ import annotations

import torch
from torch import nn

from gptqmodel_torch.framework_compat import loaded_namespace


class _Conv1DMeta(type):
    """Recognize the framework ``Conv1D`` as an instance of this class.

    Checkpoints and external callers may still construct
    ``transformers.pytorch_utils.Conv1D``. The framework class is only
    consulted when it is already imported, so this module never imports
    Transformers itself.
    """

    def __instancecheck__(cls, instance: object) -> bool:
        if super().__instancecheck__(instance):
            return True
        framework = loaded_namespace("transformers.pytorch_utils").get("Conv1D")
        return framework is not None and isinstance(instance, framework)


class Conv1D(nn.Module, metaclass=_Conv1DMeta):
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
    """Return whether ``module`` is the package or framework ``Conv1D``."""

    return isinstance(module, Conv1D)


__all__ = ["Conv1D", "is_conv1d"]
