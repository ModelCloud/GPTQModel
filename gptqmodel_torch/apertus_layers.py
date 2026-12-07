# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Apertus layers shared by dense and packed inference."""

import torch
from torch import nn

from .activations import ACT2FN, XIELUActivation
from .llama_layers import TwoProjectionMLP


class ApertusMLP(TwoProjectionMLP):
    def __init__(self, config, *, linear=nn.Linear):
        super().__init__(config.hidden_size, config.intermediate_size, bias=False, linear=linear)
        self.config = config
        if config.hidden_act == "xielu":
            # Match the dtype used to initialize the dense projections.
            self.act_fn = XIELUActivation(dtype=torch.get_default_dtype())
        else:
            self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return super().forward(x, self.act_fn)
