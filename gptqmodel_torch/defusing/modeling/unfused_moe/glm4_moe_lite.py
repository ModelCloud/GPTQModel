# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.

# Adapted from intel/auto-round
# at https://github.com/intel/auto-round/blob/main/auto_round/modeling/unfused_moe/glm_moe_light.py

from .common import DefusedGlmMoe, run_routed_experts


class LinearGlm4MoeLiteMoE(DefusedGlmMoe):
    def experts_forward(self, hidden_states, top_k_index, top_k_weights):
        return run_routed_experts(self.experts, hidden_states, top_k_weights, top_k_index, self.num_experts)
