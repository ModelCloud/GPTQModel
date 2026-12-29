# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Lara Mini's recurrent, sliding-window and global mixture-of-experts decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.deltanet_config import LaraDeltaNetConfig
from gptqmodel_torch.llama_layers import Float32GainRMSNorm

from ..configuration import ModelingConfig
from ..configuration_group import GroupedConfigMixin
from ..native.llama.modeling_llama import LlamaRotaryEmbedding
from ..native.qwen3.modeling_qwen3 import Qwen3Attention, eager_attention_forward
from ..native.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet
from ..native.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeExperts,
    Qwen3MoeForCausalLM,
    Qwen3MoeMLP,
    Qwen3MoeModelBase,
    Qwen3MoeSparseMoeBlock,
    Qwen3MoeTopKRouter,
)
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    DynamicCache,
    GradientCheckpointingLayer,
    MoeModelOutputWithPast,
    OutputRecorder,
    capture_outputs,
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
)


class LaraMiniRMSNorm(Float32GainRMSNorm):
    pass


class LaraMiniRMSNormGated(nn.Module):
    """Keep normalization, learned gain, and SiLU gate in float32 before casting back."""

    def __init__(self, hidden_size, eps=1e-6, **kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = "silu"

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight.float() * hidden_states
        hidden_states = hidden_states * F.silu(gate.float())
        return hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class LaraMiniGatedDeltaNet(Qwen3_5MoeGatedDeltaNet):
    gated_norm_class = LaraMiniRMSNormGated


class LaraMiniConfig(GroupedConfigMixin, ModelingConfig):
    DeltaNetConfig = LaraDeltaNetConfig
    config_groups = {"delta_net": DeltaNetConfig}

    model_type = "lara_mini"
    vocab_size: int = 151936
    hidden_size: int = 1024
    num_hidden_layers: int = 34
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    hidden_act: str = "silu"
    max_position_embeddings: int = 131072
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = True
    rope_parameters: dict | None = None
    attention_bias: bool = False
    attention_dropout: float = 0.0
    layer_types: list[str] | None = None
    sliding_window: int = 512
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 8
    linear_num_value_heads: int = 16
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    num_experts: int = 128
    num_experts_per_tok: int = 4
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 0.001
    output_router_logits: bool = False
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] = 151643

    def __post_init__(self, **kwargs):
        if self.layer_types is None:
            pattern = (
                "linear_attention",
                "sliding_attention",
                "linear_attention",
                "full_attention",
                "sliding_attention",
            )
            self.layer_types = [pattern[i % len(pattern)] for i in range(self.num_hidden_layers)]
        super().__post_init__(**kwargs)


class LaraMiniRouter(Qwen3MoeTopKRouter):
    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(flat.float(), self.weight.float())
        weights, experts = logits.softmax(dim=-1).topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, weights.to(flat.dtype), experts


class LaraMiniMoE(Qwen3MoeSparseMoeBlock):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.experts = Qwen3MoeExperts(config)
        self.router = LaraMiniRouter(config)
        self.shared_expert = Qwen3MoeMLP(config, intermediate_size=config.shared_expert_intermediate_size)

    def forward(self, hidden_states):
        return super().forward(hidden_states) + self.shared_expert(hidden_states)


class LaraMiniAttention(Qwen3Attention):
    """The global layers attend without positional encoding; local layers use RoPE."""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.q_norm = LaraMiniRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = LaraMiniRMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        if self.layer_type == "sliding_attention":
            return super().forward(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        shape = (*hidden_states.shape[:2], -1, self.head_dim)
        q = self.q_norm(self.q(hidden_states).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k(hidden_states).view(shape)).transpose(1, 2)
        v = self.v(hidden_states).view(shape).transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        y, weights = backend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out(y.reshape(*hidden_states.shape[:2], -1)), weights


class LaraMiniLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = LaraMiniGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = LaraMiniAttention(config, layer_idx)
        self.input_layernorm = LaraMiniRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LaraMiniRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = LaraMiniMoE(config)

    def forward(self, hidden_states, attention_mask, position_embeddings, cache=None, **kwargs):
        x = self.input_layernorm(hidden_states)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, attention_mask=attention_mask, cache=cache, **kwargs)
        else:
            x, _ = self.self_attn(x, position_embeddings, attention_mask, cache=cache, **kwargs)
        x = hidden_states + x
        return x + self.mlp(self.post_attn_layernorm(x))


class LaraMiniModel(Qwen3MoeModelBase):
    _can_set_experts_implementation = Qwen3MoeForCausalLM._can_set_experts_implementation
    config_class = LaraMiniConfig
    _no_split_modules = ["LaraMiniLayer"]
    _can_record_outputs = {
        "hidden_states": LaraMiniLayer,
        "attentions": LaraMiniAttention,
        "router_logits": OutputRecorder(LaraMiniRouter, index=0),
    }

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(LaraMiniLayer(config, i) for i in range(config.layers_hidden))
        self.norm = LaraMiniRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply one of input_ids or inputs_embeds")
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(x.shape[1], device=x.device) + offset).unsqueeze(0)
        masks = attention_mask
        if not isinstance(masks, dict):
            builders = {
                "linear_attention": create_recurrent_attention_mask,
                "full_attention": create_causal_mask,
                "sliding_attention": create_sliding_window_causal_mask,
            }
            masks = {
                kind: builders[kind](
                    config=self.config,
                    inputs_embeds=x,
                    attention_mask=attention_mask,
                    cache=cache,
                    position_ids=position_ids,
                )
                for kind in set(self.config.layer_types)
            }
        rotary = self.rotary_emb(x, position_ids)
        for layer in self.layers:
            x = layer(
                x,
                attention_mask=masks[layer.layer_type],
                position_embeddings=rotary,
                cache=cache,
                position_ids=position_ids,
                **kwargs,
            )
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x), cache=cache)


class LaraMiniForCausalLM(Qwen3MoeForCausalLM):
    _can_set_experts_implementation = Qwen3MoeForCausalLM._can_set_experts_implementation
    config_class = LaraMiniConfig
    _no_split_modules = LaraMiniModel._no_split_modules
    _can_record_outputs = LaraMiniModel._can_record_outputs

    def __init__(self, config):
        Qwen3MoeModelBase.__init__(self, config)
        self.model = LaraMiniModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.vocab_size = config.vocab
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.experts
        self.num_experts_per_tok = config.experts_per_token
        self.post_init()
