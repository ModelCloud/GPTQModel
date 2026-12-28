# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.defusing.modeling.runtime_defusion import iter_sorted_routes
from gptqmodel_torch.llama_layers import GatedMLP
from gptqmodel_torch.mla import deepseek_v3_topk
from gptqmodel_torch.nn import softmax_expert_topk


class DefusedGatedMLP(GatedMLP):
    """An explicit expert with the released gate, up, and down keys."""

    def __init__(self, config, intermediate_size=None):
        width = config.intermediate_size if intermediate_size is None else intermediate_size
        super().__init__(config.hidden_size, width, bias=False, linear=nn.Linear)
        self.config = config
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x, activation=None, *, post_activation_limit=None):
        if activation is None:
            activation = self.act_fn
        return super().forward(x, activation, post_activation_limit=post_activation_limit)


class DefusedSoftmaxRouter(nn.Module):
    """Torch router for the shared Mixtral and Qwen softmax contract."""

    def __init__(self, config, *, mixtral=False):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts if mixtral else config.num_experts
        self.norm_topk_prob = mixtral or config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        # Mixtral keeps FP32 weights and resolves ties by expert index.
        self.keep_fp32 = mixtral
        factory = torch.empty if mixtral else torch.zeros
        self.weight = nn.Parameter(factory(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states):
        logits = nn.functional.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight)
        router_input = logits.float() if self.keep_fp32 else logits
        weights, indices = softmax_expert_topk(
            router_input, self.top_k, self.norm_topk_prob, stable=self.keep_fp32
        )
        return logits, weights, indices


class DefusedSigmoidRouter(nn.Module):
    """GLM router with FP32 logits and a checkpoint-owned correction bias."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_size
        self.num_experts = config.n_routed_experts
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim, dtype=torch.float32))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, hidden_states):
        logits = nn.functional.linear(hidden_states.reshape(-1, self.hidden_dim).float(), self.weight.float())
        weights, indices = self.select(logits, inactive_score=float("-inf"))
        return logits, weights, indices

    def select(self, logits, *, inactive_score):
        config = self.config
        return deepseek_v3_topk(
            logits, self.e_score_correction_bias, config.n_group, config.topk_group,
            config.num_experts_per_tok, config.norm_topk_prob, config.routed_scaling_factor,
            inactive_score=inactive_score,
        )


class DefusedQwenMoe(nn.Module):
    """Execute explicit Qwen experts with an optional gated shared branch."""

    has_shared_expert = False

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.gate = DefusedSoftmaxRouter(config)
        self.experts = nn.ModuleList(
            DefusedGatedMLP(config, intermediate_size=config.moe_intermediate_size)
            for _ in range(self.num_experts)
        )
        if self.has_shared_expert:
            self.shared_expert = DefusedGatedMLP(config, intermediate_size=config.shared_expert_intermediate_size)
            self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states):
        shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, shape[-1])
        shared = self.shared_expert(hidden_states) if self.has_shared_expert else None
        _, weights, indices = self.gate(hidden_states)
        output = run_routed_experts(self.experts, hidden_states, weights.to(hidden_states.dtype), indices, self.num_experts)
        if shared is not None:
            output = output + self.shared_expert_gate(hidden_states).sigmoid() * shared
        return output.reshape(shape)


def run_routed_experts(
    experts: nn.ModuleList,
    hidden_states: torch.Tensor,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Run a standard top-k routed MoE expert loop over explicit expert modules."""
    final_hidden_states = torch.zeros_like(hidden_states)
    for expert_idx, slot, row in iter_sorted_routes(selected_experts.T, num_experts):
        update = experts[expert_idx](hidden_states[row]) * routing_weights[row, slot, None]
        final_hidden_states.index_add_(0, row, update.to(hidden_states.dtype))
    return final_hidden_states


class DefusedGlmMoe(nn.Module):
    """Share GLM routing and shared experts while keeping family-specific accumulation."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts = self.n_routed_experts = config.n_routed_experts
        self.experts = nn.ModuleList(
            DefusedGatedMLP(config, config.moe_intermediate_size) for _ in range(self.num_experts)
        )
        self.gate = DefusedSigmoidRouter(config)
        self.shared_experts = DefusedGatedMLP(config, config.moe_intermediate_size * config.n_shared_experts)
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.top_k = config.num_experts_per_tok

    def route_tokens_to_experts(self, router_output):
        if isinstance(router_output, tuple):
            _, weights, indices = router_output
        else:
            weights, indices = self.gate.select(router_output, inactive_score=-torch.inf)
        return indices, weights

    def forward(self, hidden_states):
        indices, weights = self.route_tokens_to_experts(self.gate(hidden_states))
        tokens = hidden_states.reshape(-1, hidden_states.size(-1))
        routed = self.experts_forward(tokens, indices, weights)
        return routed.reshape_as(hidden_states) + self.shared_experts(hidden_states)
