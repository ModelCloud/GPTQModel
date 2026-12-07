# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 4.5 mixture-of-experts decoder with interleaved rotary attention."""

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations.moe import use_experts_implementation
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeModelOutputWithPast, MoeCausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ..auto import NativePreTrainedModel
from .configuration_ernie4_5_moe import Ernie4_5_MoeConfig


class Ernie4_5_MoeRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.original_max_seq_len = self.max_seq_len_cached = config.max_position_embeddings
        self.rope_type = config.rope_parameters["rope_type"]
        initialize = ROPE_INIT_FUNCTIONS.get(self.rope_type, self.compute_default_rope_parameters)
        inv_freq, self.attention_scaling = initialize(config)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(config, **kwargs):
        powers = torch.arange(0, (config.hidden_size // config.num_attention_heads), 2, dtype=torch.float32, device=kwargs.get("device"))
        return 1 / (config.rope_parameters["rope_theta"] ** (powers / (config.hidden_size // config.num_attention_heads))), 1.0

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        angles = position_ids.float().unsqueeze(-1) * self.inv_freq.float()
        phase = torch.cat((angles, angles), dim=-1)
        return (phase.cos() * self.attention_scaling).to(x.dtype), (phase.sin() * self.attention_scaling).to(x.dtype)


def rotate_half(x):
    return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    width = cos.shape[-1] // 2
    cos = cos[..., :width].repeat_interleave(2, dim=-1).unsqueeze(unsqueeze_dim)
    sin = sin[..., :width].repeat_interleave(2, dim=-1).unsqueeze(unsqueeze_dim)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def repeat_kv(hidden_states, n_rep):
    return hidden_states.repeat_interleave(n_rep, dim=1) if n_rep != 1 else hidden_states


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    scores = (query @ key.transpose(-2, -1)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    weights = nn.functional.dropout(weights, dropout, training=module.training)
    return (weights @ value).transpose(1, 2).contiguous(), weights


class Ernie4_5_MoeAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = (config.hidden_size // config.num_attention_heads)
        self.scaling = self.head_dim ** -0.5
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = 0.0
        self.is_causal = True
        query_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=config.use_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.use_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.use_bias)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=config.use_bias)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, self.head_dim)
        q = self.q_proj(hidden_states).reshape(shape).transpose(1, 2)
        k = self.k_proj(hidden_states).reshape(shape).transpose(1, 2)
        v = self.v_proj(hidden_states).reshape(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(self, q, k, v, attention_mask, scaling=self.scaling, dropout=0.0, **kwargs)
        return self.o_proj(context.reshape(batch, length, -1)), weights


class Ernie4_5_MoeMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.use_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.use_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.use_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Ernie4_5_MoeRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        values = hidden_states.float()
        inverse_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (values * inverse_rms).to(hidden_states.dtype) * self.weight

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Ernie4_5_MoeStatics(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.e_score_correction_bias = nn.Parameter(torch.zeros(1, config.moe_num_experts), requires_grad=False)

    def forward(self, hidden_states):
        return hidden_states + self.e_score_correction_bias


class Ernie4_5_MoeTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.moe_k
        self.num_experts = config.moe_num_experts
        self.norm_min = config.moe_norm_min
        self.weight = nn.Parameter(torch.empty(self.num_experts, config.hidden_size))
        self.moe_statics = Ernie4_5_MoeStatics(config)

    def forward(self, hidden_states):
        logits = nn.functional.linear(hidden_states.float(), self.weight.float())
        scores = logits.softmax(dim=-1)
        indices = self.moe_statics(scores).topk(self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(self.norm_min)
        return logits, weights, indices


@use_experts_implementation
class Ernie4_5_MoeExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts = config.moe_num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]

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


class Ernie4_5_MoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_dim = config.hidden_size
        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_k
        self.gate = Ernie4_5_MoeTopKRouter(config)
        self.experts = Ernie4_5_MoeExperts(config)
        width = config.moe_num_shared_experts * config.moe_intermediate_size
        self.shared_experts = Ernie4_5_MoeMLP(config, width) if width else None

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        _, weights, indices = self.gate(flat)
        output = self.experts(flat, indices, weights)
        if self.shared_experts is not None:
            output = output + self.shared_experts(flat)
        return output.reshape_as(hidden_states)


def load_balancing_loss_func(gate_logits, num_experts=None, top_k=2, attention_mask=None):
    if not isinstance(gate_logits, tuple) or not gate_logits:
        return 0
    logits = torch.cat([part.to(gate_logits[0].device) for part in gate_logits])
    probabilities = logits.softmax(dim=-1)
    assignments = nn.functional.one_hot(probabilities.topk(top_k, dim=-1).indices, num_classes=num_experts).float()
    if attention_mask is None:
        frequency = assignments.mean(dim=0)
        importance = probabilities.mean(dim=0)
    else:
        mask = attention_mask.reshape(-1).repeat(logits.shape[0] // attention_mask.numel()).to(device=logits.device, dtype=torch.float32)
        frequency = (assignments * mask[:, None, None]).sum(0) / mask.sum()
        importance = (probabilities * mask[:, None]).sum(0) / mask.sum()
    return (frequency * importance).sum() * num_experts


class Ernie4_5_MoeDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Ernie4_5_MoeAttention(config, layer_idx)
        use_experts = (config.moe_layer_start_index <= layer_idx <= config.moe_layer_end_index
                       and (layer_idx - config.moe_layer_start_index) % config.moe_layer_interval == 0)
        self.mlp = Ernie4_5_MoeSparseMoeBlock(config) if use_experts else Ernie4_5_MoeMLP(config)
        self.input_layernorm = Ernie4_5_MoeRMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Ernie4_5_MoeRMSNorm(self.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False,
                position_embeddings=None, **kwargs):
        update, _ = self.self_attn(self.input_layernorm(hidden_states), position_embeddings=position_embeddings,
                                   attention_mask=attention_mask, cache=cache, position_ids=position_ids, **kwargs)
        hidden_states = hidden_states + update
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class Ernie4_5_MoePreTrainedModel(NativePreTrainedModel):
    config_class = Ernie4_5_MoeConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Ernie4_5_MoeDecoderLayer"]
    _supports_flash_attn = _supports_sdpa = _supports_flex_attn = True
    _can_compile_fullgraph = _supports_attention_backend = True
    _keep_in_fp32_modules_strict = ["gate.weight", "e_score_correction_bias"]
    _keys_to_ignore_on_load_unexpected = ["mtp"]
    _keys_shared_with_mtp = [r"^model\.norm\.weight$"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Ernie4_5_MoeExperts):
            nn.init.normal_(module.gate_up_proj, std=self.config.initializer_range)
            nn.init.normal_(module.down_proj, std=self.config.initializer_range)
        elif isinstance(module, Ernie4_5_MoeTopKRouter):
            nn.init.normal_(module.weight, std=self.config.initializer_range)
        elif isinstance(module, Ernie4_5_MoeStatics):
            nn.init.zeros_(module.e_score_correction_bias)

    _can_record_outputs = {"router_logits": OutputRecorder(Ernie4_5_MoeTopKRouter, index=0), "hidden_states": Ernie4_5_MoeDecoderLayer, "attentions": Ernie4_5_MoeAttention}


class Ernie4_5_MoeModel(Ernie4_5_MoePreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(self.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(Ernie4_5_MoeDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Ernie4_5_MoeRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Ernie4_5_MoeRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds.")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(hidden.size(1), device=hidden.device) + start).unsqueeze(0)
        mask = create_causal_mask(self.config, hidden, attention_mask, cache, position_ids)
        rotary = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=mask, position_ids=position_ids, cache=cache,
                           use_cache=use_cache, position_embeddings=rotary, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache)


class Ernie4_5_MoeForCausalLM(Ernie4_5_MoePreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.moe_num_experts
        self.num_experts_per_tok = config.moe_k
        self.model = Ernie4_5_MoeModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=config.use_bias)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, output_router_logits=None, logits_to_keep=0, **kwargs):
        if output_router_logits is None:
            output_router_logits = self.config.output_router_logits
        output = self.model(output_router_logits=output_router_logits, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs) if labels is not None else None
        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(output.router_logits, self.num_experts, self.num_experts_per_tok, attention_mask)
            if loss is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, router_logits=output.router_logits, logits=logits, cache=output.cache,
                                      hidden_states=output.hidden_states, attentions=output.attentions)


__all__ = ["Ernie4_5_MoeForCausalLM", "Ernie4_5_MoeModel", "Ernie4_5_MoePreTrainedModel"]
