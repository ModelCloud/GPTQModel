# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.
from torch import nn

from gptqmodel_torch.activations import ACT2FN


class LinearGlm4vTextMLP(nn.Module):
    """GLM4V text MLP with the fused gate/up projection split into two linears."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        """Reproduce the original fused GLM4V text MLP using split linear layers."""
        gate = self.gate(hidden_states)
        up = self.up(hidden_states)
        # Match the original fused `gate_up_proj.chunk(2, dim=-1)` activation path.
        return self.down(up * self.activation_fn(gate))
