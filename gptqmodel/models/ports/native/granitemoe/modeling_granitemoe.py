# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Granite decoder with top-k routed feed-forward experts."""

import torch
from torch import nn
from torch.nn import functional as F

from transformers import initialization as init
from gptqmodel_torch.activations import ACT2FN
from transformers.integrations.moe import use_experts_implementation
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import can_return_tuple
from transformers.utils.output_capturing import OutputRecorder

from ..granite.modeling_granite import (
    GraniteAttention, GraniteForCausalLM, GraniteModel, GranitePreTrainedModel, GraniteRMSNorm,
    GraniteRotaryEmbedding, apply_rotary_pos_emb, eager_attention_forward, repeat_kv, rotate_half,
)
from .configuration_granitemoe import GraniteMoeConfig


class GraniteMoeTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.local_experts
        self.top_k = config.experts_per_token
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.hidden_size))

    def forward(self, hidden_states):
        scores = F.linear(hidden_states, self.weight)
        selected, indices = scores.topk(self.top_k, dim=-1)
        return scores, selected.softmax(dim=-1, dtype=torch.float32).to(hidden_states.dtype), indices


@use_experts_implementation
class GraniteMoeExperts(nn.Module):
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
            slots, rows = torch.where(top_k_index.T == expert)
            if rows.numel():
                gate, up = F.linear(hidden_states[rows], self.gate_up_proj[expert]).chunk(2, dim=-1)
                output = F.linear(self.act_fn(gate) * up, self.down[expert])
                combined.index_add_(0, rows, (output * top_k_weights[rows, slots, None]).to(combined.dtype))
        return combined


class GraniteMoeMoE(nn.Module):
    router_class = GraniteMoeTopKRouter
    experts_class = GraniteMoeExperts

    def __init__(self, config):
        super().__init__()
        self.input_size = config.hidden_size
        self.router = self.router_class(config)
        self.experts = self.experts_class(config)

    def forward(self, layer_input):
        tokens = layer_input.reshape(-1, self.input_size)
        _, weights, indices = self.router(tokens)
        return self.experts(tokens, indices, weights).reshape_as(layer_input)


class GraniteMoeAttention(GraniteAttention):
    pass


class GraniteMoeRMSNorm(GraniteRMSNorm):
    pass


class GraniteMoeRotaryEmbedding(GraniteRotaryEmbedding):
    pass


class GraniteMoeDecoderLayer(GradientCheckpointingLayer):
    attention_class = GraniteMoeAttention
    norm_class = GraniteMoeRMSNorm
    moe_class = GraniteMoeMoE

    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.residual_multiplier = config.residual_multiplier
        self.self_attn = self.attention_class(config, layer_idx)
        self.input_layernorm = self.norm_class(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = self.norm_class(config.hidden_size, config.rms_norm_eps)
        self.block_sparse_moe = self.moe_class(config)

    def _feed_forward(self, values):
        return self.block_sparse_moe(values)

    def forward(self, hidden_states, attention_mask=None, cache=None, position_embeddings=None, **kwargs):
        attention, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask,
                                      cache=cache, position_embeddings=position_embeddings, **kwargs)
        residual = hidden_states + self.residual_multiplier * attention
        return residual + self.residual_multiplier * self._feed_forward(self.post_attention_layernorm(residual))


class GraniteMoePreTrainedModel(GranitePreTrainedModel):
    _can_set_experts_implementation_cached_value = True
    config_class = GraniteMoeConfig
    _no_split_modules = ["GraniteMoeDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(GraniteMoeTopKRouter, index=0),
        "hidden_states": GraniteMoeDecoderLayer,
        "attentions": GraniteMoeAttention,
    }

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, GraniteMoeTopKRouter):
            init.normal_(module.weight, std=self.config.initializer_range)
        if isinstance(module, GraniteMoeExperts):
            init.normal_(module.gate_up_proj, std=self.config.initializer_range)
            init.normal_(module.down, std=self.config.initializer_range)


class GraniteMoeModel(GraniteModel, GraniteMoePreTrainedModel):
    _can_set_experts_implementation_cached_value = True
    config_class = GraniteMoeConfig
    decoder_class = GraniteMoeDecoderLayer
    norm_class = GraniteMoeRMSNorm
    rotary_class = GraniteMoeRotaryEmbedding
    output_class = MoeModelOutputWithPast


def load_balancing_loss_func(gate_logits, num_experts=None, top_k=2, attention_mask=None):
    if not isinstance(gate_logits, tuple):
        return 0
    device = gate_logits[0].device
    probabilities = torch.cat([layer.to(device) for layer in gate_logits]).softmax(-1)
    experts = probabilities.topk(top_k, dim=-1).indices
    choices = F.one_hot(experts, num_classes=num_experts).float()
    if attention_mask is None:
        frequency = choices.mean(0)
        mass = probabilities.mean(0)
    else:
        valid = attention_mask.reshape(-1).to(device).repeat(len(gate_logits)).unsqueeze(-1)
        frequency = (choices * valid.unsqueeze(-1)).sum(0) / valid.sum()
        mass = (probabilities * valid).sum(0) / valid.sum()
    return (frequency * mass).sum() * num_experts


class GraniteMoeForCausalLM(GraniteForCausalLM, GraniteMoePreTrainedModel):
    _can_set_experts_implementation_cached_value = True
    config_class = GraniteMoeConfig
    model_class = GraniteMoeModel

    def __init__(self, config):
        super().__init__(config)
        self.num_experts = config.local_experts
        self.num_experts_per_tok = config.experts_per_token
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.logits_scaling = config.logits_scaling

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, output_router_logits=None, logits_to_keep=0, **kwargs):
        capture_router = self.config.output_router_logits if output_router_logits is None else output_router_logits
        result = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            cache=cache, inputs_embeds=inputs_embeds, output_router_logits=capture_router,
                            return_dict=True, **kwargs)
        selection = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(result.last_hidden_state[:, selection]) / self.logits_scaling
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels,
                                                              vocab_size=self.vocab_size, **kwargs)
        auxiliary = None
        if capture_router:
            auxiliary = load_balancing_loss_func(result.router_logits, self.num_experts,
                                                 self.num_experts_per_tok, attention_mask)
            if loss is not None:
                loss = loss + self.router_aux_loss_coef * auxiliary.to(loss.device)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=auxiliary, logits=logits, cache=result.cache,
                                         hidden_states=result.hidden_states, attentions=result.attentions,
                                         router_logits=result.router_logits)


__all__ = ["GraniteMoeForCausalLM", "GraniteMoeModel", "GraniteMoePreTrainedModel"]
