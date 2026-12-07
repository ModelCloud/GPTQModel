# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Phi MoE decoder with sequential SparseMixer expert selection."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_rope_utils import dynamic_rope_update
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.output_capturing import OutputRecorder

from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
    rotate_half,
)
from ..mixtral import modeling_mixtral as mixtral
from .configuration_phimoe import PhimoeConfig

load_balancing_loss_func = mixtral.load_balancing_loss_func


class PhimoeRotaryEmbedding(LlamaRotaryEmbedding):
    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        params = self.config.rope_parameters
        scale = self.attention_scaling
        frequencies = self.inv_freq
        if self.rope_type == "longrope":
            long_context = position_ids.max() + 1 > params["original_max_position_embeddings"]
            scale = params["long_mscale"] if long_context else params["short_mscale"]
            frequencies = self.original_inv_freq
        phase = position_ids.float().unsqueeze(-1) * frequencies.float()
        phase = torch.cat((phase, phase), dim=-1)
        return (phase.cos() * scale).to(x.dtype), (phase.sin() * scale).to(x.dtype)


class PhimoeAttention(LlamaAttention):
    pass


class PhimoeMultiplier(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, multiplier, selected_experts, masked_gates, mask_for_one):
        ctx.save_for_backward(multiplier, selected_experts, masked_gates)
        return multiplier * mask_for_one

    @staticmethod
    def backward(ctx, grad_at_output):
        weights, selected, probabilities = ctx.saved_tensors
        scale = weights * grad_at_output
        grad = -probabilities * scale
        grad.scatter_add_(1, selected, scale)
        return grad, None, None, None, None


def sparsemixer(scores, jitter_eps, training, top_k=2):
    remaining = scores
    weights, selections = [], []
    for slot in range(top_k):
        maximum, best = remaining.max(dim=-1, keepdim=True)
        difference = (maximum - remaining) / torch.maximum(remaining.abs(), maximum)
        allowed = remaining.masked_fill(difference > 2 * jitter_eps, -torch.inf)
        probabilities = F.softmax(allowed, dim=-1)
        if training:
            selected = (allowed - torch.empty_like(allowed).exponential_().log()).argmax(-1, keepdim=True)
            weight = probabilities.gather(1, selected)
            sample = torch.rand_like(weight)
            if slot:
                # SparseMixer redraws its midpoint sample after selecting the next expert.
                sample.uniform_()
            full = (selected == best) | (sample > 0.75)
            weight = PhimoeMultiplier.apply(
                scores, weight, selected, probabilities, torch.where(full, 1.0, 0.3333).to(weight.dtype)
            )
        else:
            selected = best
            weight = probabilities.gather(1, selected)
        remaining = remaining.scatter(1, selected, -torch.inf)
        weights.append(weight)
        selections.append(selected)
    return torch.cat(weights, dim=-1), torch.cat(selections, dim=-1)


class PhimoeExperts(mixtral.MixtralExperts):
    pass


class PhimoeTopKRouter(nn.Linear):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.num_local_experts, bias=False)
        self.router_jitter_noise = config.router_jitter_noise
        self.input_jitter_noise = config.input_jitter_noise
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts

    def forward(self, hidden_states):
        logits = super().forward(hidden_states)
        weights, selected = sparsemixer(logits, self.router_jitter_noise, self.training, self.top_k)
        return logits, weights, selected


class PhimoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = PhimoeTopKRouter(config)
        self.experts = PhimoeExperts(config)
        self.input_jitter_noise = config.input_jitter_noise

    def forward(self, hidden_states):
        if self.training and self.input_jitter_noise:
            noise = torch.empty_like(hidden_states).uniform_(1 - self.input_jitter_noise, 1 + self.input_jitter_noise)
            hidden_states = hidden_states * noise
        flat = hidden_states.flatten(0, 1)
        _, weights, selected = self.router(flat)
        return self.experts(flat, selected, weights).reshape_as(hidden_states)


class PhimoeDecoderLayer(mixtral.MixtralDecoderLayer):
    attention_class = PhimoeAttention
    norm_class = nn.LayerNorm
    mlp_class = PhimoeSparseMoeBlock


class PhimoePreTrainedModel(mixtral.MixtralPreTrainedModel):
    config_class = PhimoeConfig
    _no_split_modules = ["PhimoeDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": PhimoeDecoderLayer,
        "attentions": PhimoeAttention,
        "router_logits": OutputRecorder(PhimoeTopKRouter, index=0),
    }


class PhimoeModel(PhimoePreTrainedModel, mixtral.MixtralModel):
    rotary_class = PhimoeRotaryEmbedding
    norm_class = nn.LayerNorm
    layer_class = PhimoeDecoderLayer


class PhimoeForCausalLM(PhimoePreTrainedModel, mixtral.MixtralForCausalLM):
    decoder_class = PhimoeModel
    forward = deprecate_kwarg("past_key_values", "5.28", new_name="cache")(mixtral.MixtralForCausalLM.forward)

    def __init__(self, config):
        super().__init__(config)
        if config.lm_head_bias:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=True)
            self.post_init()


class PhimoeForSequenceClassification(PhimoePreTrainedModel, mixtral.MixtralForSequenceClassification):
    decoder_class = PhimoeModel


__all__ = ["PhimoePreTrainedModel", "PhimoeModel", "PhimoeForCausalLM", "PhimoeForSequenceClassification"]
