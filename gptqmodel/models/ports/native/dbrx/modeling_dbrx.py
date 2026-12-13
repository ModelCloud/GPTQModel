# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DBRX decoder for checkpoints with fused QKV and vertically stacked expert matrices."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.nn import dbrx_topk

from ...dbrx_ops import apply_rotary_pos_emb, eager_attention_forward, load_balancing_loss_func, router_query_mask
from ...runtime import (
    ALL_ATTENTION_FUNCTIONS,
    GradientCheckpointingLayer,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    slice_logits_to_keep,
)
from ..auto import NativePreTrainedModel
from ..mistral.modeling_mistral import MistralRotaryEmbedding
from .configuration_dbrx import DbrxConfig


class DbrxRotaryEmbedding(MistralRotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(config, device=None, **kwargs):
        dim = config.d_model // config.attention_heads
        exponent = torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim
        return 1 / config.rope_parameters["rope_theta"] ** exponent, 1.0


class DbrxAttention(nn.Module):
    def __init__(self, config, layer_idx=None, **kwargs):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.d_model // config.attention_heads
        self.kv_width = self.head_dim * config.attn_config.kv_n_heads
        self.num_key_value_groups = config.attention_heads // config.attn_config.kv_n_heads
        self.scaling = self.head_dim ** -0.5
        self.is_causal = True
        self.fused_qkv = nn.Linear(config.d_model, config.d_model + 2 * self.kv_width, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, cache=None, **kwargs):
        batch, length, width = hidden_states.shape
        packed = self.fused_qkv(hidden_states)
        clip = self.config.attn_config.clip_qkv
        if clip is not None:
            packed = packed.clamp(-clip, clip)
        q, k, v = (t.reshape(batch, length, -1, self.head_dim).transpose(1, 2)
                   for t in packed.split((width, self.kv_width, self.kv_width), dim=-1))
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        result, weights = attention(self, q, k, v, attention_mask, scaling=self.scaling,
                                    dropout=self.config.attn_config.attn_pdrop if self.training else 0.0, **kwargs)
        return self.out(result.reshape(batch, length, width)), weights


class DbrxNormAttentionNorm(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.resid_pdrop = config.resid_pdrop
        self.norm_1 = nn.LayerNorm(config.d_model, bias=False)
        self.self_attn = DbrxAttention(config, layer_idx)
        self.norm_2 = nn.LayerNorm(config.d_model, bias=False)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        update, _ = self.self_attn(self.norm_1(hidden_states), attention_mask=attention_mask,
                              position_embeddings=position_embeddings, cache=cache, **kwargs)
        residual = hidden_states + F.dropout(update, self.resid_pdrop, self.training)
        return residual, self.norm_2(residual)


class DbrxRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.Linear(config.hidden_size, config.moe_num_experts, bias=False)
        self.jitter = config.moe_jitter_eps

    def forward(self, hidden_states):
        tokens = hidden_states.reshape(-1, self.layer.in_features)
        if self.training and self.jitter:
            tokens = tokens * torch.empty_like(tokens).uniform_(1 - self.jitter, 1 + self.jitter)
        return self.layer(tokens)


class DbrxExpertGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        shape = (config.moe_num_experts * config.ffn_hidden_size, config.hidden_size)
        self.w1 = nn.Parameter(torch.empty(shape))
        self.v1 = nn.Parameter(torch.empty(shape))
        self.w2 = nn.Parameter(torch.empty(shape))
        self.activation_fn = ACT2FN[config.ffn_act_fn["name"]]

    def forward(self, x, expert_w1, expert_v1, expert_w2):
        features = self.activation_fn(F.linear(x, expert_w1)) * F.linear(x, expert_v1)
        return features @ expert_w2


class DbrxExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.moe_num_experts
        self.hidden_size = config.hidden_size
        self.ffn_hidden_size = config.ffn_hidden_size
        self.mlp = DbrxExpertGLU(config)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        tokens = hidden_states.flatten(0, 1)
        result = torch.zeros_like(tokens)
        matrices = (parameter.split(self.ffn_hidden_size) for parameter in (self.mlp.w1, self.mlp.v1, self.mlp.w2))
        for expert, weights in enumerate(zip(*matrices)):
            slot, row = torch.where(top_k_index.T == expert)
            update = self.mlp(tokens[row], *weights) * top_k_weights[row, slot, None]
            result.index_add_(0, row, update.to(tokens.dtype))
        return result.reshape_as(hidden_states)


class DbrxFFN(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        config = config.ffn_config
        self.router = DbrxRouter(config)
        self.experts = DbrxExperts(config)
        self.top_k = config.moe_top_k
        self.norm_order = config.moe_normalize_expert_weights

    def forward(self, hidden_states):
        logits = self.router(hidden_states)
        probabilities = logits.softmax(dim=-1, dtype=torch.float32)
        weights, ids = dbrx_topk(probabilities, self.top_k, self.norm_order)
        return self.experts(hidden_states, ids, weights.to(hidden_states.dtype))


class DbrxBlock(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.norm_attn_norm = DbrxNormAttentionNorm(config, layer_idx)
        self.ffn = DbrxFFN(config)
        self.resid_pdrop = config.resid_pdrop

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, cache=None, **kwargs):
        residual, normalized = self.norm_attn_norm(hidden_states, position_embeddings, attention_mask, cache, **kwargs)
        return residual + F.dropout(self.ffn(normalized), self.resid_pdrop, self.training)


class DbrxPreTrainedModel(NativePreTrainedModel):
    config_class = DbrxConfig
    base_model_prefix = "transformer"
    _no_split_modules = ["DbrxBlock"]
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": DbrxBlock, "attentions": DbrxAttention,
                           "router_logits": OutputRecorder(DbrxRouter, index=0)}

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DbrxExpertGLU):
            for parameter in module.parameters(recurse=False):
                nn.init.normal_(parameter, std=self.config.initializer_range)


class DbrxModel(DbrxPreTrainedModel):
    _input_embed_layer = "token_embedding"

    def __init__(self, config):
        super().__init__(config)
        self.rotary_emb = DbrxRotaryEmbedding(config)
        self.token_embedding = nn.Embedding(config.vocab, config.d_model, padding_idx=config.pad_token_id)
        self.blocks = nn.ModuleList(DbrxBlock(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.d_model, bias=False)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        x = F.dropout(x, self.config.emb_pdrop, self.training)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.shape[1], device=x.device) + offset).unsqueeze(0)
        mask = create_causal_mask(self.config, x, attention_mask, cache, position_ids)
        rotary = self.rotary_emb(x, position_ids)
        for block in self.blocks:
            x = block(x, attention_mask=mask, position_embeddings=rotary, cache=cache, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.final_layernorm(x), cache=cache)


class DbrxForCausalLM(DbrxPreTrainedModel, GenerationMixin):
    def __init__(self, config):
        super().__init__(config)
        self.transformer = DbrxModel(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab, bias=False)
        self.post_init()

    @can_return_tuple
    @merge_with_config_defaults
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, output_router_logits=None, logits_to_keep=0, **kwargs):
        router_mask = None
        if output_router_logits and attention_mask is not None:
            length = (input_ids if input_ids is not None else inputs_embeds).shape[1]
            router_mask = router_query_mask(attention_mask, length, cache)
        output = self.transformer(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                  cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache,
                                  output_router_logits=output_router_logits, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels,
                                                             vocab_size=self.config.vocab, **kwargs)
        aux_loss = None
        if output_router_logits:
            cfg = self.config.ffn_config
            aux_loss = load_balancing_loss_func(output.router_logits, cfg.moe_num_experts, cfg.moe_top_k, router_mask)
            if loss is not None:
                loss = loss + cfg.moe_loss_weight * aux_loss.to(loss.device)
        return MoeCausalLMOutputWithPast(logits=logits, loss=loss, aux_loss=aux_loss, cache=output.cache,
                                         hidden_states=output.hidden_states, attentions=output.attentions,
                                         router_logits=output.router_logits)
