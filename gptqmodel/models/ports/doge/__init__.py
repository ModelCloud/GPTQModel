# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Doge decoder with value-dependent attention bias and product-key experts."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.output_capturing import OutputRecorder

from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import LlamaMLP, LlamaRMSNorm, LlamaRotaryEmbedding
from ..native.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeForCausalLM,
    Qwen3MoeModel,
    Qwen3MoePreTrainedModel,
    apply_rotary_pos_emb,
    eager_attention_forward,
)


class DogeConfig(LlamaConfig):
    model_type = "doge"
    vocab_size: int = 32768
    hidden_size: int = 1024
    intermediate_size: int = 2048
    num_attention_heads: int = 8
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    hidden_dropout: float = 0.0
    sliding_window: int | None = None
    keep_window_size: int = 2048
    is_moe: bool = False
    num_experts: int = 16384
    num_experts_per_tok: int = 64
    norm_topk_prob: bool = False
    output_router_logits: bool = False
    router_aux_loss_coef: float = 0.001


class DogeAttention(Qwen3MoeAttention):
    def __init__(self, config, idx):
        super().__init__(config, idx)
        self.keep_window_size = config.keep_window_size
        self.A = nn.Parameter(torch.zeros(config.num_key_value_heads))
        self.dt_proj = nn.Linear(self.v_proj.out_features, config.num_key_value_heads, bias=config.attention_bias)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        b, t, _ = hidden_states.shape
        shape = (b, t, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        length = v.shape[2]
        delta = self.dt_proj(v.transpose(1, 2).reshape(b, length, -1))
        bias = (self.A * F.softplus(delta)).exp().transpose(1, 2).unsqueeze(2).expand(-1, -1, t, -1)
        minimum = torch.finfo(q.dtype).min
        if attention_mask is None:
            disallowed = torch.ones(t, length, dtype=torch.bool, device=q.device).triu(length - t + 1)
        elif attention_mask.dtype == torch.bool:
            disallowed = ~attention_mask
        else:
            disallowed = attention_mask != 0
        bias = bias.masked_fill(disallowed, minimum)
        if length > self.keep_window_size:
            kept = bias.topk(self.keep_window_size, sorted=False).indices
            selected = torch.zeros_like(bias, dtype=torch.bool).scatter_(-1, kept, True)
            bias = bias.masked_fill(~selected, minimum)
        bias = bias.repeat_interleave(self.num_key_value_groups, dim=1)
        interface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        output, weights = interface(self, q, k, v, bias, scaling=self.scaling,
                                    dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.o_proj(output.reshape(b, t, -1)), weights


class DogeCDMoE(LlamaMLP):
    def __init__(self, config):
        super().__init__(config)
        self.num_keys = math.isqrt(config.num_experts)
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.router_gate = nn.Linear(config.hidden_size, 2 * self.num_keys, bias=False)
        self.up_embed = nn.Embedding(config.num_experts, config.hidden_size)
        self.down_embed = nn.Embedding(config.num_experts, config.hidden_size)

    def forward(self, x):
        tokens = x.flatten(0, -2)
        keys = self.router_gate(x).reshape(2, tokens.shape[0], self.num_keys)
        # Each expert corresponds to a pair of product keys.
        values, indices = keys.topk(self.num_keys, dim=-1)
        left, right = values.unbind()
        scores = (left.unsqueeze(-1) + right.unsqueeze(-2)).flatten(1)
        left_idx, right_idx = indices.unbind()
        pairs = (left_idx.unsqueeze(-1) * self.num_keys + right_idx.unsqueeze(-2)).flatten(1)
        logits, slots = scores.topk(self.top_k)
        experts = pairs.gather(-1, slots)
        weights = logits.softmax(-1, dtype=torch.float32).to(tokens.dtype)
        expansion = self.down_embed(experts) @ tokens.unsqueeze(-1)
        values = weights * self.act_fn(expansion.squeeze(-1))
        contribution = values.unsqueeze(1) @ self.up_embed(experts)
        return super().forward(x) + contribution.view_as(x), keys


class DogeDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, idx):
        super().__init__()
        self.input_residual = nn.Parameter(torch.ones(config.hidden_size))
        self.post_attention_residual = nn.Parameter(torch.ones(config.hidden_size))
        self.self_attn = DogeAttention(config, idx)
        self.mlp = DogeCDMoE(config) if config.is_moe else LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, hidden_states, **kwargs):
        attended, _ = self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        residual = hidden_states * self.input_residual + self.dropout(attended)
        branch = self.mlp(self.post_attention_layernorm(residual))
        if isinstance(branch, tuple):
            branch = branch[0]
        return residual * self.post_attention_residual + self.dropout(branch)


class DogeModel(Qwen3MoePreTrainedModel):
    _can_set_experts_implementation_cached_value = False
    config_class = DogeConfig
    _no_split_modules = ["DogeDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(DogeCDMoE, index=1),
        "hidden_states": DogeDecoderLayer,
        "attentions": DogeAttention,
    }
    _supports_flash_attn = False
    forward = Qwen3MoeModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(DogeDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class DogeForCausalLM(Qwen3MoeForCausalLM):
    _can_set_experts_implementation_cached_value = False
    config_class = DogeConfig
    _no_split_modules = DogeModel._no_split_modules
    _can_record_outputs = DogeModel._can_record_outputs
    _supports_flash_attn = False

    def __init__(self, config):
        Qwen3MoePreTrainedModel.__init__(self, config)
        self.model = DogeModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.vocab_size = config.vocab_size
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.post_init()
