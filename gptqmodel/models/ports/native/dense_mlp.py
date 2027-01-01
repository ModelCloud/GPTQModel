# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.llama_layers import GatedMLP


class ActivatedGatedMLP(GatedMLP):
    def __init__(self, hidden_size, intermediate_size, hidden_act, *, bias):
        super().__init__(hidden_size, intermediate_size, bias=bias, linear=nn.Linear)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        return self.down(self.act_fn(self.gate(x)) * self.up(x))

    forward.gated_projection_tail = ("gate", "up", "act_fn", "down")


class DenseDecoderMLP(ActivatedGatedMLP):
    """Bias-free decoder MLP with the standard hidden_act configuration."""

    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size, config.hidden_act, bias=False)
        self.config = config


class BiasedDecoderMLP(ActivatedGatedMLP):
    """Decoder MLP whose projection bias follows ``config.mlp_bias``."""

    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size, config.hidden_act, bias=config.mlp_bias)
        self.config = config
