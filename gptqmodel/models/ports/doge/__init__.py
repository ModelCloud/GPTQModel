# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Doge decoder with value-dependent attention bias and product-key experts."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FLASH
from gptqmodel_torch.attention import doge_attn_bias
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import LlamaMLP, LlamaRMSNorm, LlamaRotaryEmbedding
from ..native.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeAttn,
    Qwen3MoeForCausalLM,
    Qwen3MoeModel,
    Qwen3MoeModelBase,
    apply_rotary_pos_emb,
    eager_attn_forward,
)
from ..runtime import GenericForSequenceClassification, GradientCheckpointingLayer, OutputRecorder, capture_outputs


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


class DogeAttn(Qwen3MoeAttn):
    def __init__(self, config, idx):
        super().__init__(config, idx)
        self.keep_window_size = config.keep_window_size
        self.A = nn.Parameter(torch.zeros(config.kv_heads))
        self.dt_proj = nn.Linear(self.v.out_features, config.kv_heads, bias=config.attention_bias)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        b, t, _ = hidden_states.shape
        shape = (b, t, -1, self.head_dim)
        q = self.q_norm(self.q(hidden_states).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k(hidden_states).view(shape)).transpose(1, 2)
        v = self.v(hidden_states).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        bias = doge_attn_bias(v, attention_mask, t, self.kv_groups, self.A, self.dt_proj,
                                   self.keep_window_size)
        interface = self.config.attention_plan.kernel or eager_attn_forward
        output, weights = interface(self, q, k, v, bias, scaling=self.scaling,
                                    dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.out(output.reshape(b, t, -1)), weights


class DogeCDMoE(LlamaMLP):
    def __init__(self, config):
        super().__init__(config)
        self.num_keys = math.isqrt(config.experts)
        self.top_k = config.experts_per_token
        self.norm_topk_prob = config.norm_topk_prob
        self.router_gate = nn.Linear(config.hidden_size, 2 * self.num_keys, bias=False)
        self.up_embed = nn.Embedding(config.experts, config.hidden_size)
        self.down_embed = nn.Embedding(config.experts, config.hidden_size)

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
        self.post_attn_residual = nn.Parameter(torch.ones(config.hidden_size))
        self.self_attn = DogeAttn(config, idx)
        self.mlp = DogeCDMoE(config) if config.is_moe else LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, hidden_states, **kwargs):
        attended, _ = self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        residual = hidden_states * self.input_residual + self.dropout(attended)
        branch = self.mlp(self.post_attn_layernorm(residual))
        if isinstance(branch, tuple):
            branch = branch[0]
        return residual * self.post_attn_residual + self.dropout(branch)


class DogeModel(Qwen3MoeModelBase):
    supports_experts = False
    config_class = DogeConfig
    no_split_modules = ["DogeDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(DogeCDMoE, index=1),
        "hidden_states": DogeDecoderLayer,
        "attentions": DogeAttn,
    }
    attn_features = Qwen3MoeModelBase.attn_features - FLASH
    forward = Qwen3MoeModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(DogeDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class DogeForCausalLM(Qwen3MoeForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    supports_experts = False
    config_class = DogeConfig
    no_split_modules = DogeModel.no_split_modules
    _can_record_outputs = DogeModel._can_record_outputs
    attn_features = Qwen3MoeForCausalLM.attn_features - FLASH

    def __init__(self, config):
        Qwen3MoeModelBase.__init__(self, config)
        self.model = DogeModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.vocab = config.vocab
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.routed_experts = config.experts
        self.experts_per_token = config.experts_per_token
        self.post_init()


class DogeForSequenceClassification(GenericForSequenceClassification, Qwen3MoeModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = DogeConfig
    base_model_class = DogeModel
    supports_experts = False
    no_split_modules = DogeModel.no_split_modules
    _can_record_outputs = DogeModel._can_record_outputs
    attn_features = DogeModel.attn_features
