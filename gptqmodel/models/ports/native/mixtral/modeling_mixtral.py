# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mixtral decoder with token-wise top-k routing and packed expert weights."""

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.integrations.moe import use_experts_implementation
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder

from ..mistral import modeling_mistral as mistral
from .configuration_mixtral import MixtralConfig


class MixtralTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.experts_per_token
        self.weight = nn.Parameter(torch.empty(config.local_experts, config.hidden_size))

    def forward(self, hidden_states):
        logits = nn.functional.linear(hidden_states.reshape(-1, self.weight.shape[1]), self.weight)
        probabilities = logits.softmax(dim=-1, dtype=torch.float32)
        weights, indices = probabilities.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, weights.to(hidden_states.dtype), indices


@use_experts_implementation
class MixtralExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.local_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]

    @property
    def down_proj(self):
        """Transformers experts-interface ABI: its grouped path reads ``down_proj``."""
        return self.down

    def forward(self, hidden_states, top_k_index, top_k_weights):
        combined = torch.zeros_like(hidden_states)
        for expert in range(self.num_experts):
            token, slot = torch.where(top_k_index == expert)
            selected = hidden_states[token]
            gate, value = nn.functional.linear(selected, self.gate_up_proj[expert]).chunk(2, dim=-1)
            output = nn.functional.linear(self.act_fn(gate) * value, self.down[expert])
            combined.index_add_(0, token, (output * top_k_weights[token, slot, None]).to(combined.dtype))
        return combined


class MixtralSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.jitter_noise = config.router_jitter_noise
        self.router = MixtralTopKRouter(config)
        self.experts = MixtralExperts(config)

    def forward(self, hidden_states):
        if self.training and self.jitter_noise:
            noise = torch.empty_like(hidden_states).uniform_(1 - self.jitter_noise, 1 + self.jitter_noise)
            hidden_states = hidden_states * noise
        tokens = hidden_states.flatten(0, 1)
        _, weights, indices = self.router(tokens)
        return self.experts(tokens, indices, weights).reshape_as(hidden_states)


class MixtralRMSNorm(mistral.MistralRMSNorm):
    pass


class MixtralRotaryEmbedding(mistral.MistralRotaryEmbedding):
    pass


class MixtralAttention(mistral.MistralAttention):
    pass


class MixtralDecoderLayer(mistral.MistralDecoderLayer):
    attention_class = MixtralAttention
    mlp_class = MixtralSparseMoeBlock
    norm_class = MixtralRMSNorm


class MixtralPreTrainedModel(mistral.MistralPreTrainedModel):
    _can_set_experts_implementation_cached_value = True
    config_class = MixtralConfig
    _no_split_modules = ["MixtralDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": MixtralDecoderLayer,
        "attentions": MixtralAttention,
        "router_logits": OutputRecorder(MixtralTopKRouter, index=0),
    }

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (MixtralExperts, MixtralTopKRouter)):
            for parameter in module.parameters(recurse=False):
                nn.init.normal_(parameter, std=self.config.initializer_range)


class MixtralModel(MixtralPreTrainedModel, mistral.MistralModel):
    layer_class = MixtralDecoderLayer
    rotary_class = MixtralRotaryEmbedding
    norm_class = MixtralRMSNorm
    output_class = MoeModelOutputWithPast


def load_balancing_loss_func(gate_logits, num_experts=None, top_k=2, attention_mask=None):
    if not isinstance(gate_logits, tuple):
        return 0
    device = gate_logits[0].device
    routes = torch.zeros(num_experts, device=device)
    mass = torch.zeros_like(routes)
    token_count = 0
    for logits in gate_logits:
        probabilities = logits.softmax(dim=-1)
        selected = probabilities.topk(top_k).indices
        probabilities = probabilities.float()
        if attention_mask is None:
            counts = torch.bincount(selected.flatten(), minlength=num_experts)
            token_count += logits.shape[0]
        else:
            mask = attention_mask.to(device=logits.device, dtype=torch.float32).reshape(-1)
            counts = mask.new_zeros(num_experts)
            counts.scatter_add_(0, selected.flatten(), mask[:, None].expand_as(selected).reshape(-1))
            probabilities = probabilities * mask[:, None]
            token_count += mask.sum().to(device)
        routes = routes + counts.to(device)
        mass = mass + probabilities.sum(dim=0).to(device)
    return num_experts * ((routes / token_count) * (mass / token_count)).sum()


class MixtralForCausalLM(MixtralPreTrainedModel, mistral.MistralForCausalLM):
    decoder_class = MixtralModel

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, labels=None, use_cache=None, output_router_logits=None, logits_to_keep=0, **kwargs):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                         cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache,
                         output_router_logits=output_router_logits, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(out.last_hidden_state[:, indices])
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels,
                                                             vocab_size=self.vocab_size, **kwargs)
        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(out.router_logits, self.config.local_experts,
                                                self.config.experts_per_token, attention_mask)
            if loss is not None:
                loss = loss + self.config.router_aux_loss_coef * aux_loss.to(loss.device)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, cache=out.cache,
                                         hidden_states=out.hidden_states, attentions=out.attentions,
                                         router_logits=out.router_logits)


class MixtralForTokenClassification(MixtralPreTrainedModel, mistral.MistralForTokenClassification):
    decoder_class = MixtralModel


class MixtralForSequenceClassification(MixtralPreTrainedModel, mistral.MistralForSequenceClassification):
    decoder_class = MixtralModel


class MixtralForQuestionAnswering(MixtralPreTrainedModel, mistral.MistralForQuestionAnswering):
    decoder_class = MixtralModel
