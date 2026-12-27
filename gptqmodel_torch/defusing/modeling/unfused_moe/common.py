# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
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
        self.keep_fp32 = mixtral
        factory = torch.empty if mixtral else torch.zeros
        self.weight = nn.Parameter(factory(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states):
        logits = nn.functional.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight)
        router_input = logits.float() if self.keep_fp32 else logits
        weights, indices = softmax_expert_topk(router_input, self.top_k, self.norm_topk_prob)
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


def router_logits_from_output(router_output):
    """Return raw router logits from a router tensor or the Transformers 5.22 tuple.

    Transformers 5.22 routers return ``(router_logits, topk_weights,
    topk_indices)``. Defuser keeps its own grouped top-k selection, so it only
    needs the raw logits; the router's precomputed top-k is intentionally
    discarded so the routing math stays byte-identical across Transformers
    versions.
    """
    if isinstance(router_output, tuple):
        return router_output[0]
    return router_output


def run_routed_experts(
    experts: nn.ModuleList,
    hidden_states: torch.Tensor,
    routing_weights: torch.Tensor,
    selected_experts: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Run a standard top-k routed MoE expert loop over explicit expert modules."""
    hidden_dim = hidden_states.shape[-1]
    final_hidden_states = torch.zeros(
        (hidden_states.shape[0], hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
    )

    expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=num_experts).permute(2, 1, 0)
    expert_hit = torch.nonzero(expert_mask.sum(dim=(-1, -2)), as_tuple=False).flatten()

    for expert_idx in expert_hit.tolist():
        expert_layer = experts[expert_idx]
        idx, top_x = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
        current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]
        final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))

    return final_hidden_states


class DefusedGroupedSigmoidRouting:
    """Grouped sigmoid routing shared by the GLM4 MoE and GLM4-MoE-Lite blocks."""

    def route_tokens_to_experts(self, router_logits):
        """Keep the released Defuser grouped selection mask for the routed block."""
        weights, indices = self.gate.select(router_logits_from_output(router_logits), inactive_score=0)
        return indices, weights
