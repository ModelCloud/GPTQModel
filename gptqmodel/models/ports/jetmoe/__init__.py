# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""JetMoE's independently routed attention-head and feed-forward projections."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.mixtral import select_expert_scores
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import (
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attn_forward,
)
from ..native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM, Qwen3MoeModel, Qwen3MoeModelBase
from ..runtime import GenericForSequenceClassification, GradientCheckpointingLayer, OutputRecorder, capture_outputs
from ..runtime import initialization as init


class JetMoeConfig(LlamaConfig):
    model_type = "jetmoe"
    hidden_size: int = 2048
    intermediate_size: int = 5632
    num_hidden_layers: int = 12
    num_key_value_heads: int = 16
    kv_channels: int = 128
    num_local_experts: int = 8
    num_experts_per_tok: int = 2
    max_position_embeddings: int = 4096
    activation_function: str = "silu"
    tie_word_embeddings: bool = True
    output_router_logits: bool = False
    aux_loss_coef: float = 0.01
    initializer_range: float = 0.01
    sliding_window = None

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        from gptqmodel_torch.grouped_expert_config import normalize_jetmoe_config

        return super().from_dict(normalize_jetmoe_config(config_dict), **kwargs)

    def __post_init__(self, **kwargs):
        self.num_attention_heads = self.num_key_value_heads * self.num_experts_per_tok
        self.head_dim = self.kv_channels
        super().__post_init__(**kwargs)


class JetMoeExpertLinear(nn.Module):
    """One bank of matrices. Quantization makes each selected matrix a callable linear."""

    def __init__(self, count, width_in, width_out):
        super().__init__()
        self.num_experts = count
        self.input_size = width_in
        self.output_size = width_out
        self.weight = nn.Parameter(torch.empty(count, width_out, width_in))

    def forward(self, tokens, counts):
        return torch.cat([F.linear(chunk, weight) for chunk, weight in zip(tokens.split(counts), self.weight, strict=True)])

    def apply_routes(self, x, indices):
        # Execute contiguous token groups using the same ABI before and after Defuser
        # installs callable per-expert linears. Keep route order for the weighted sum.
        slots = indices.flatten().argsort(stable=True)
        rows = slots // indices.shape[-1]
        grouped = x[rows] if x.ndim == 2 else x.flatten(0, 1)[slots]
        counts = indices.flatten().bincount(minlength=self.num_experts).tolist()
        projected = self(grouped, counts)
        return projected[slots.argsort()].view(*indices.shape, self.output_size)


class JetMoeRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.Linear(config.hidden_size, config.local_experts, bias=False)
        self.top_k = config.experts_per_token

    def forward(self, x):
        logits = self.layer(x).float()
        scores, indices = select_expert_scores(logits, None, self.top_k, normalize=False)
        return logits, indices, scores.softmax(-1).to(x.dtype)


class JetMoeExpertPair(nn.Module):
    def __init__(self, config, input_width, output_width):
        super().__init__()
        self.router = JetMoeRouter(config)
        self.input_linear = JetMoeExpertLinear(config.local_experts, config.hidden_size, input_width)
        self.output_linear = JetMoeExpertLinear(config.local_experts, output_width, config.hidden_size)
        self.bias = nn.Parameter(torch.zeros(config.hidden_size))

    def combine(self, features, indices, weights):
        projected = self.output_linear.apply_routes(features, indices)
        return (weights.unsqueeze(-1) * projected).sum(1) + self.bias


class JetMoeMLP(JetMoeExpertPair):
    def __init__(self, config):
        super().__init__(config, 2 * config.intermediate_size, config.intermediate_size)
        self.activation = ACT2FN[config.activation_function]

    def forward(self, x):
        tokens = x.flatten(0, -2)
        _, indices, weights = self.router(tokens)
        gate, up = self.input_linear.apply_routes(tokens, indices).chunk(2, dim=-1)
        return self.combine(self.activation(gate) * up, indices, weights).view_as(x)


class JetMoeAttn(nn.Module):
    def __init__(self, config, idx):
        super().__init__()
        self.config = config
        self.layer_idx = idx
        self.width = config.kv_heads * config.kv_channels
        self.head_dim = config.kv_channels
        self.experts = JetMoeExpertPair(config, self.width, self.width)
        self.kv_proj = nn.Linear(config.hidden_size, 2 * self.width, bias=False)
        self.kv_groups = 1
        self.scaling = self.head_dim**-0.5
        self.is_causal = True

    def forward(self, x, position_embeddings, attention_mask=None, cache=None, **kwargs):
        b, t, _ = x.shape
        tokens = x.flatten(0, -2)
        _, indices, weights = self.experts.router(tokens)
        q = self.experts.input_linear.apply_routes(tokens, indices).view(b, t, -1, self.head_dim).transpose(1, 2)
        k, v = [part.reshape(b, t, -1, self.head_dim).transpose(1, 2) for part in self.kv_proj(x).chunk(2, -1)]
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        repeats = self.config.experts_per_token
        k, v = k.repeat(1, repeats, 1, 1), v.repeat(1, repeats, 1, 1)
        interface = self.config.attention_plan.kernel or eager_attn_forward
        features, attn = interface(self, q, k, v, attention_mask, scaling=self.scaling,
                                   dropout=self.config.attention_dropout if self.training else 0.0, **kwargs)
        return self.experts.combine(features.reshape(b * t, repeats, self.width), indices, weights).view_as(x), attn


class JetMoeDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, idx, norm_eps):
        super().__init__()
        self.self_attn = JetMoeAttn(config, idx)
        self.mlp = JetMoeMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, norm_eps)

    def forward(self, hidden_states, **kwargs):
        result, _ = self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        x = hidden_states + result
        return x + self.mlp(self.post_attn_layernorm(x))


class JetMoeModel(Qwen3MoeModelBase):
    block_norm_eps = None
    supports_experts = False
    config_class = JetMoeConfig
    no_split_modules = ["JetMoeDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(JetMoeRouter, index=0),
        "attentions": JetMoeAttn,
        "hidden_states": JetMoeDecoderLayer,
    }
    forward = Qwen3MoeModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        norm_eps = self.block_norm_eps or config.rms_norm_eps
        self.layers = nn.ModuleList(JetMoeDecoderLayer(config, i, norm_eps) for i in range(config.layers_hidden))
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, JetMoeExpertLinear) and "weight" in module._parameters:
            init.normal_(module.weight, std=self.config.initializer_range)


class JetMoeForCausalLM(Qwen3MoeForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    supports_experts = False
    config_class = JetMoeConfig
    no_split_modules = JetMoeModel.no_split_modules
    _can_record_outputs = JetMoeModel._can_record_outputs

    def __init__(self, config):
        Qwen3MoeModelBase.__init__(self, config)
        self.model = JetMoeModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.vocab = config.vocab
        self.router_aux_loss_coef = config.aux_loss_coef
        self.routed_experts = config.local_experts
        self.experts_per_token = config.experts_per_token
        self.post_init()


class JetMoeClassificationModel(JetMoeModel):
    # The classification ABI applies rms_norm_eps only to the final norm.
    block_norm_eps = 1e-6


class JetMoeForSequenceClassification(GenericForSequenceClassification, Qwen3MoeModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    supports_experts = False
    config_class = JetMoeConfig
    base_model_class = JetMoeClassificationModel
    no_split_modules = JetMoeModel.no_split_modules
    _can_record_outputs = JetMoeModel._can_record_outputs
