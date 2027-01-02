# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Aria's grouped routed linear layers and always-active shared feed-forward experts."""

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.dense_mlp import ActivatedGatedMLP
from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import (
    LlamaAttn,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
    LlamaModelBase,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)
from ..runtime import GradientCheckpointingLayer, use_experts_implementation
from ..runtime import initialization as init


class AriaTextConfig(LlamaConfig):
    model_type = "aria_text"
    intermediate_size: int = 4096
    pad_token_id: int | None = 2
    moe_num_experts: int = 8
    moe_topk: int = 2
    moe_num_shared_experts: int = 2


@use_experts_implementation(is_transposed=True)
class AriaExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.moe_num_experts
        # Routed Aria experts are always SiLU-gated; only shared experts follow hidden_act.
        self.act_fn = ACT2FN["silu"]
        self.fused_gate_up = nn.Parameter(torch.empty(self.num_experts, config.hidden_size, 2 * config.intermediate_size))
        self.down = nn.Parameter(torch.empty(self.num_experts, config.intermediate_size, config.hidden_size))

    @property
    def gate_up_proj(self):
        """Transformers experts-interface ABI: its grouped path reads ``gate_up_proj``."""
        return self.fused_gate_up

    @property
    def down_proj(self):
        """Transformers experts-interface ABI: its grouped path reads ``down_proj``."""
        return self.down

    def forward(self, x, indices, scores):
        result = torch.zeros_like(x)
        for expert in indices.unique().tolist():
            rows, slots = torch.where(indices == expert)
            gate, up = (x[rows] @ self.fused_gate_up[expert]).chunk(2, dim=-1)
            output = (self.act_fn(gate) * up) @ self.down[expert]
            result.index_add_(0, rows, (output * scores[rows, slots, None]).to(result.dtype))
        return result


class AriaSharedExpertsMLP(ActivatedGatedMLP):
    def __init__(self, config):
        super().__init__(
            config.hidden_size,
            config.intermediate_size * config.moe_num_shared_experts,
            config.hidden_act,
            bias=config.mlp_bias,
        )
        self.config = config


class AriaTextMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.moe_topk
        self.router = nn.Linear(config.hidden_size, config.moe_num_experts, bias=False)
        self.shared_experts = AriaSharedExpertsMLP(config)
        self.experts = AriaExperts(config)

    def forward(self, x):
        tokens = x.flatten(0, -2)
        logits, indices = self.router(tokens).topk(self.top_k, dim=-1)
        scores = logits.softmax(dim=-1, dtype=torch.float32).to(tokens.dtype)
        return self.shared_experts(x) + self.experts(tokens, indices, scores).view_as(x)


class AriaTextDecoderLayer(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, idx):
        super().__init__()
        self.self_attn = LlamaAttn(config, idx)
        self.mlp = AriaTextMoE(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)


class AriaTextModel(LlamaModelBase):
    supports_experts = True

    config_class = AriaTextConfig
    no_split_modules = ["AriaTextDecoderLayer"]
    _can_record_outputs = {"hidden_states": AriaTextDecoderLayer, "attentions": LlamaAttn}
    forward = LlamaModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(AriaTextDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, AriaExperts):
            init.normal_(module.fused_gate_up, std=self.config.initializer_range)
            init.normal_(module.down, std=self.config.initializer_range)


class AriaTextForCausalLM(LlamaForCausalLM):
    forward_traits = TOKEN_FORWARD
    supports_experts = True

    text_traits = PAGED_TEXT
    config_class = AriaTextConfig
    no_split_modules = AriaTextModel.no_split_modules
    _can_record_outputs = AriaTextModel._can_record_outputs

    def __init__(self, config):
        LlamaModelBase.__init__(self, config)
        self.model = AriaTextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.vocab = config.vocab
        self.post_init()
