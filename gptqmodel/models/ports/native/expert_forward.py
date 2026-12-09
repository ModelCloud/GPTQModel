# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn


class GatedExpertsForward:
    def forward(self, hidden_states, top_k_index, top_k_weights):
        output = torch.zeros_like(hidden_states)
        slots = top_k_index.transpose(0, 1)
        for expert in range(self.num_experts):
            rank, tokens = torch.where(slots == expert)
            if tokens.numel() == 0:
                continue
            gate, up = nn.functional.linear(hidden_states[tokens], self.gate_up_proj[expert]).chunk(2, dim=-1)
            update = nn.functional.linear(self.act_fn(gate) * up, self.down_proj[expert])
            weighted = update * top_k_weights[tokens, rank, None]
            output.index_add_(0, tokens, weighted.to(output.dtype))
        return output
