# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.

from gptqmodel_torch.mixtral import apply_experts

from .common import DefusedGlmMoe


class LinearGlm4MoeMoE(DefusedGlmMoe):
    def moe(self, hidden_states, topk_indices, topk_weights):
        return apply_experts(
            hidden_states, self.experts, topk_indices, topk_weights, accumulation_dtype=topk_weights.dtype
        ).to(hidden_states.dtype)

    experts_forward = moe
