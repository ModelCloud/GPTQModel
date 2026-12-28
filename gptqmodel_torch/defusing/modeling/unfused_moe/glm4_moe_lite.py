# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.

# Adapted from intel/auto-round
# at https://github.com/intel/auto-round/blob/main/auto_round/modeling/unfused_moe/glm_moe_light.py

import torch
import torch.nn as nn

from .common import DefusedGatedMLP, DefusedGroupedSigmoidRouting, DefusedSigmoidRouter, run_routed_experts


class LinearGlm4MoeLiteMoE(DefusedGroupedSigmoidRouting, nn.Module):
    """
    A mixed expert module containing shared experts.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts = config.num_local_experts

        self.experts = nn.ModuleList(
            [DefusedGatedMLP(config, intermediate_size=config.moe_intermediate_size) for _ in range(self.num_experts)]
        )

        self.gate = DefusedSigmoidRouter(config)
        self.shared_experts = DefusedGatedMLP(
            config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )
        self.n_routed_experts = config.n_routed_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.top_k = config.num_experts_per_tok

    def experts_forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        return run_routed_experts(self.experts, hidden_states, top_k_weights, top_k_index, self.num_experts)

    def forward(self, hidden_states):
        residuals = hidden_states
        orig_shape = hidden_states.shape
        router_output = self.gate(hidden_states)
        topk_indices, topk_weights = self.route_tokens_to_experts(router_output)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.experts_forward(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states
