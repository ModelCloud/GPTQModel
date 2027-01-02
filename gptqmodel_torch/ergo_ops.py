# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Wide operations shared by the two Ergo runtimes."""

import torch
from torch import nn

from .nn import rms_norm


class ErgoRMSNorm(nn.Module):
    initialize_unit_gain = True

    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.float32))
        self.eps = eps

    def forward(self, x):
        return (rms_norm(x.float(), self.eps) * self.weight).to(x.dtype)


class ErgoResidualGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, dtype=torch.float32))

    def forward(self, update, residual):
        mix = self.weight.sigmoid()
        return mix * update + (1 - mix.square()).sqrt() * residual


def ergo_fp32_linear(x, weight):
    weight = weight.to(x.dtype)
    flat = x.reshape(-1, x.shape[-1])
    if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16):
        output = torch.mm(flat, weight.T, out_dtype=torch.float32)
    else:
        output = torch.mm(flat.float(), weight.T.float())
    return output.reshape(*x.shape[:-1], weight.shape[0])


class ErgoFP32Linear(nn.Linear):
    def forward(self, x):
        return ergo_fp32_linear(x, self.weight)
