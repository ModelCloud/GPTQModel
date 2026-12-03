# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ZAYA1 compressed convolutional attention and evolving decision adapters."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from ..mellum import MellumPreTrainedModel
from ..native.laguna.modeling_laguna import LagunaRotaryEmbedding
from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import LlamaRMSNorm, apply_rotary_pos_emb, eager_attention_forward
from ..native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts, Qwen3MoeForCausalLM


class ZayaConfig(LlamaConfig):
    model_type = "zaya"
    vocab_size: int = 262272
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 128
    max_position_embeddings: int = 131072
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-5
    pad_token_id: int | None = 0
    bos_token_id: int | None = 2
    eos_token_id: int | list[int] | None = 106
    router_hidden_size: int = 256
    cca_time0: int = 2
    cca_time1: int = 2
    moe_intermediate_size: int = 2048
    num_experts: int = 16
    num_experts_per_tok: int = 1
    output_router_logits: bool = False
    sliding_window: int | None = None
    layer_types: list[str] | None = None
    lm_head_bias: bool = False

    def __post_init__(self, **kwargs):
        if self.num_experts_per_tok != 1:
            raise ValueError("ZAYA1 uses a single routing decision per token.")
        if self.layer_types is None:
            self.layer_types = ["hybrid"] * self.num_hidden_layers
        if self.rope_parameters is None:
            self.rope_parameters = {
                kind: {"rope_type": "default", "rope_theta": theta, "partial_rotary_factor": 0.5}
                for kind, theta in (("hybrid", 5000000.0), ("hybrid_sliding", 10000.0))
            }
        super().__post_init__(**kwargs)


class ZayaCCAProjection(nn.Module):
    def __init__(self, config, idx):
        super().__init__()
        self.layer_idx = idx
        self.dim = config.head_dim
        self.groups = config.num_attention_heads // config.num_key_value_heads
        qwidth = self.dim * config.num_attention_heads
        kwidth = self.dim * config.num_key_value_heads
        self.q_proj = nn.Linear(config.hidden_size, qwidth, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kwidth, bias=config.attention_bias)
        self.v_proj_current = nn.Linear(config.hidden_size, kwidth // 2, bias=config.attention_bias)
        self.v_proj_delayed = nn.Linear(config.hidden_size, kwidth // 2, bias=config.attention_bias)
        channels = qwidth + kwidth
        self.conv_qk_depthwise = nn.Conv1d(channels, channels, config.cca_time0, groups=channels)
        self.conv_qk_grouped = nn.Conv1d(channels, channels, config.cca_time1, groups=channels // self.dim)
        self.context = config.cca_time0 + config.cca_time1 - 2

    def forward(self, x, padding_mask, cache):
        b, t, _ = x.shape
        if padding_mask is not None:
            x = x * padding_mask[:, -t:, None].to(x.dtype)
        q, k = self.q_proj(x), self.k_proj(x)
        conv_input = torch.cat((q, k), dim=-1).transpose(1, 2)
        delayed = self.v_proj_delayed(x)
        previous = self.v_proj_delayed(x.new_zeros(b, 1, x.shape[-1]))
        if cache is not None:
            if cache.has_previous_state(self.layer_idx):
                previous = cache.layers[self.layer_idx].recurrent_states[0].unsqueeze(1)
            if self.context:
                conv_input = cache.update_conv_state(conv_input, self.layer_idx, conv_kernel_size=self.context)
        conv_input = conv_input[..., -(t + self.context):]
        conv_input = F.pad(conv_input, (t + self.context - conv_input.shape[-1], 0))
        filtered = self.conv_qk_grouped(self.conv_qk_depthwise(conv_input)).transpose(1, 2)
        qconv, kconv = filtered.split((q.shape[-1], k.shape[-1]), dim=-1)
        q = q.view(b, t, -1, self.dim)
        k = k.view(b, t, -1, self.dim)
        mixed = (q + k.repeat_interleave(self.groups, dim=2)) * 0.5
        mixed_k = mixed.view(b, t, k.shape[2], self.groups, self.dim).mean(dim=3)
        shifted = torch.cat((previous, delayed[:, :-1]), dim=1)
        if cache is not None:
            cache.update_recurrent_state(delayed[:, -1], self.layer_idx)
        v = torch.cat((self.v_proj_current(x), shifted), dim=-1)
        return mixed + qconv.view_as(q), mixed_k + kconv.view_as(k), v.view_as(k)


class ZayaQKNorm(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.temp = nn.Parameter(torch.zeros(config.num_key_value_heads))
        self.scale = config.head_dim**0.5

    def forward(self, q, k):
        def normalize(x):
            norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            return x * (self.scale / norm.clamp_min(torch.finfo(x.dtype).eps))
        return normalize(q), normalize(k) * self.temp.view(1, 1, -1, 1)


class ZayaAttention(nn.Module):
    def __init__(self, config, idx):
        super().__init__()
        self.config = config
        self.layer_idx = idx
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.o_proj = nn.Linear(config.num_attention_heads * config.head_dim, config.hidden_size, bias=config.attention_bias)
        self.qkv_proj = ZayaCCAProjection(config, idx)
        self.qk_norm = ZayaQKNorm(config)
        self.scaling = config.head_dim**-0.5
        self.is_causal = True
        self.sliding_window = config.sliding_window if config.layer_types[idx] == "hybrid_sliding" else None

    def forward(self, x, attention_mask, position_embeddings, cache=None, conv_mask=None, **kwargs):
        q, k, v = self.qkv_proj(x, conv_mask, cache)
        q, k = self.qk_norm(q, k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        rotary_width = position_embeddings[0].shape[-1]
        qr, kr = apply_rotary_pos_emb(q[..., :rotary_width], k[..., :rotary_width], *position_embeddings)
        q = torch.cat((qr, q[..., rotary_width:]), dim=-1)
        k = torch.cat((kr, k[..., rotary_width:]), dim=-1)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        interface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = interface(self, q, k, v, attention_mask, scaling=self.scaling,
                                     sliding_window=self.sliding_window,
                                     dropout=self.config.attention_dropout if self.training else 0.0, **kwargs)
        return self.o_proj(context.flatten(2)), weights


class ZayaRouterMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.router_hidden_size
        self.norm = LlamaRMSNorm(width, config.rms_norm_eps)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, config.num_experts + 1, bias=False)

    def forward(self, state):
        x = F.gelu(self.fc1(self.norm(state)))
        return self.out_proj(F.gelu(self.fc2(x)))


class ZayaRouter(nn.Module):
    def __init__(self, config, idx):
        super().__init__()
        self.down_proj = nn.Linear(config.hidden_size, config.router_hidden_size)
        self.router_mlp = ZayaRouterMLP(config)
        if idx:
            self.router_states_scale = nn.Parameter(torch.ones(config.router_hidden_size))
        self.balancing_biases = nn.Buffer(torch.zeros(config.num_experts + 1))
        self.num_experts = config.num_experts

    def forward(self, x, previous):
        state = self.down_proj(x)
        if previous is not None:
            state = state + previous * self.router_states_scale
        logits = self.router_mlp(state).flatten(0, -2)
        probs = logits.softmax(-1)
        indices = (probs.float() + self.balancing_biases).topk(1, dim=-1).indices
        weights = probs.gather(-1, indices).to(x.dtype)
        discard = indices == self.num_experts
        return logits, weights.masked_fill(discard, 0), indices.masked_fill(discard, 0), state


class ZayaSparseMoE(nn.Module):
    def __init__(self, config, idx):
        super().__init__()
        self.gate = ZayaRouter(config, idx)
        self.experts = Qwen3MoeExperts(config)

    def forward(self, x, previous):
        _, weights, indices, state = self.gate(x, previous)
        return self.experts(x.flatten(0, -2), indices, weights).view_as(x), state


class ZayaResidualScale(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_states_scale = nn.Parameter(torch.ones(config.hidden_size))
        self.hidden_states_bias = nn.Parameter(torch.zeros(config.hidden_size))
        self.residual_scale = nn.Parameter(torch.ones(config.hidden_size))
        self.residual_bias = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(self, branch, residual):
        return (branch + self.hidden_states_bias) * self.hidden_states_scale + (residual + self.residual_bias) * self.residual_scale


class ZayaDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, idx):
        super().__init__()
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = ZayaAttention(config, idx)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = ZayaSparseMoE(config, idx)
        self.post_attention_residual_scale = ZayaResidualScale(config)
        self.post_mlp_residual_scale = ZayaResidualScale(config)

    def forward(self, hidden_states, router_states=None, **kwargs):
        branch, _ = self.self_attn(self.input_layernorm(hidden_states.to(self.input_layernorm.weight.dtype)), **kwargs)
        x = self.post_attention_residual_scale(branch, hidden_states)
        branch, state = self.mlp(self.post_attention_layernorm(x.to(self.post_attention_layernorm.weight.dtype)), router_states)
        return self.post_mlp_residual_scale(branch, x), state


class ZayaModel(MellumPreTrainedModel):
    # The expert dispatcher is defined in the module that provides the reused expert bank.
    _can_set_experts_implementation = Qwen3MoeForCausalLM._can_set_experts_implementation
    config_class = ZayaConfig
    _no_split_modules = ["ZayaDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(ZayaRouter, index=0),
        "hidden_states": ZayaDecoderLayer,
        "attentions": ZayaAttention,
    }

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.input_hidden_states_bias = nn.Parameter(torch.zeros(config.hidden_size))
        self.input_hidden_states_scale = nn.Parameter(torch.ones(config.hidden_size))
        self.layers = nn.ModuleList(ZayaDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LagunaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(x.shape[1], device=x.device).unsqueeze(0) + offset
        opts = {"config": self.config, "inputs_embeds": x, "attention_mask": attention_mask,
                "cache": cache, "position_ids": position_ids}
        kinds = set(self.config.layer_types)
        masks = {kind: (create_sliding_window_causal_mask if kind == "hybrid_sliding" else create_causal_mask)(**opts)
                 for kind in kinds}
        conv_mask = create_recurrent_attention_mask(**opts)
        rotary = {kind: self.rotary_emb(x, position_ids, kind) for kind in kinds}
        x = ((x + self.input_hidden_states_bias) * self.input_hidden_states_scale).float()
        state = None
        for kind, layer in zip(self.config.layer_types, self.layers, strict=True):
            x, state = layer(x, router_states=state, attention_mask=masks[kind], conv_mask=conv_mask,
                             position_embeddings=rotary[kind], cache=cache, **kwargs)
        return MoeModelOutputWithPast(last_hidden_state=self.norm(x.to(self.norm.weight.dtype)), cache=cache)


class ZayaForCausalLM(Qwen3MoeForCausalLM, MellumPreTrainedModel):
    _can_set_experts_implementation = Qwen3MoeForCausalLM._can_set_experts_implementation
    config_class = ZayaConfig
    _no_split_modules = ZayaModel._no_split_modules
    _can_record_outputs = ZayaModel._can_record_outputs

    def __init__(self, config):
        MellumPreTrainedModel.__init__(self, config)
        self.model = ZayaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=config.lm_head_bias)
        self.vocab_size = config.vocab_size
        self.num_experts = config.num_experts
        self.num_experts_per_tok = 1
        self.router_aux_loss_coef = 0.0
        self.post_init()
