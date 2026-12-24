# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Step-3.5-Flash decoder implemented for GPT-QModel's native runtime."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gptqmodel.utils.deterministic_order import deterministic_topk
from gptqmodel_torch.attention import eager_gqa_forward
from gptqmodel_torch.nn import apply_partial_rotary_pos_emb

from ..model_entry import TypedPreTrainedModel
from ..rope_parameters import ROPE_INIT_FUNCTIONS
from ..rotary import PatternRotaryEmbedding
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    Cache,
    DynamicCache,
    FlashAttentionKwargs,
    GenerationMixin,
    GradientCheckpointingLayer,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    OutputRecorder,
    TransformersKwargs,
    Unpack,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration_step3p5 import Step3p5Config


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    if attention_mask is not None:
        attention_mask = attention_mask[..., : key.shape[-2]]
    return eager_gqa_forward(
        module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
    )


class Step3p5RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        values = hidden_states.float()
        variance = values.square().mean(dim=-1, keepdim=True)
        normed = values * torch.rsqrt(variance + self.variance_epsilon)
        normed = normed * (self.weight.float() + 1.0)
        return normed.to(dtype)


class Step3p5RotaryEmbedding(PatternRotaryEmbedding):
    def __init__(self, config: Step3p5Config):
        super().__init__(config, layer_types=list(dict.fromkeys(config.layer_types)))

    def _head_dim(self, kind: str) -> int:
        if kind == "sliding_attention":
            return self.config.sliding_attention_head_dim
        return self.config.head_dim

    def compute_frequencies(self, kind: str, device=None):
        parameters = self.config.rope_parameters[kind]
        rope_type = parameters.get("rope_type", "default")
        head_dim = self._head_dim(kind)
        width = int(head_dim * float(parameters.get("partial_rotary_factor", 1.0)))
        theta = float(parameters["rope_theta"])

        if rope_type == "default":
            powers = torch.arange(0, width, 2, dtype=torch.float32, device=device) / width
            return theta ** (-powers), 1.0
        if rope_type == "llama3":
            powers = torch.arange(0, width, 2, dtype=torch.float32, device=device) / width
            inv_freq = theta ** (-powers)
            factor = float(parameters["factor"])
            old_context = float(parameters["original_max_position_embeddings"])
            low_factor = float(parameters["low_freq_factor"])
            high_factor = float(parameters["high_freq_factor"])
            low_wavelength = old_context / low_factor
            high_wavelength = old_context / high_factor
            wavelength = 2.0 * math.pi / inv_freq
            scaled = torch.where(wavelength > low_wavelength, inv_freq / factor, inv_freq)
            smooth = (old_context / wavelength - low_factor) / (high_factor - low_factor)
            smoothed = (1.0 - smooth) * scaled / factor + smooth * scaled
            medium = (wavelength >= high_wavelength) & (wavelength <= low_wavelength)
            return torch.where(medium, smoothed, scaled), 1.0
        return ROPE_INIT_FUNCTIONS[rope_type](self.config, device=device, layer_type=kind)


class Step3p5MLP(nn.Module):
    def __init__(self, config: Step3p5Config, intermediate_size: int | None = None, limit: float | None = None):
        super().__init__()
        inner = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate = nn.Linear(config.hidden_size, inner, bias=False)
        self.up = nn.Linear(config.hidden_size, inner, bias=False)
        self.down = nn.Linear(inner, config.hidden_size, bias=False)
        self.limit = float(limit) if limit is not None and limit > 0 else None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        up = self.up(hidden_states)
        gate = F.silu(self.gate(hidden_states))
        if self.limit is not None:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return self.down(gate * up)


class Step3p5Experts(nn.Module):
    """Packed routed experts, expanded into canonical per-expert linears by Defuser."""

    _unfused_experts = False
    is_transposed = False

    def __init__(self, config: Step3p5Config, limit: float | None = None):
        super().__init__()
        self.num_experts = config.experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.limit = float(limit) if limit is not None and limit > 0 else None
        self.gate = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
        )
        self.up = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
        )
        self.down = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )

    def __len__(self) -> int:
        return sum(1 for name in self._modules if name.isdigit())

    def __iter__(self):
        for name in sorted(self._modules, key=lambda value: int(value) if value.isdigit() else -1):
            if name.isdigit():
                yield self._modules[name]

    def _apply_gate(self, fused: torch.Tensor) -> torch.Tensor:
        gate, up = fused.chunk(2, dim=-1)
        gate = F.silu(gate)
        if self.limit is not None:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return gate * up

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        original_shape = hidden_states.shape
        tokens = hidden_states.reshape(-1, self.hidden_dim)
        indices = top_k_index.reshape(tokens.size(0), -1)
        weights = top_k_weights.reshape(tokens.size(0), -1)
        output = torch.zeros_like(tokens)

        for expert_idx in range(self.num_experts):
            slot, token = torch.where(indices.transpose(0, 1) == expert_idx)
            if token.numel() == 0:
                continue
            expert_input = tokens[token].float()
            gate = F.linear(expert_input, self.gate[expert_idx].float())
            up = F.linear(expert_input, self.up[expert_idx].float())
            gate = F.silu(gate)
            if self.limit is not None:
                gate = gate.clamp(max=self.limit)
                up = up.clamp(min=-self.limit, max=self.limit)
            expert_output = F.linear(gate * up, self.down[expert_idx].float())
            expert_output = expert_output * weights[token, slot, None].float()
            output[token] = output[token] + expert_output.to(output.dtype)

        return output.reshape(original_shape)


class Step3p5Router(nn.Module):
    def __init__(self, config: Step3p5Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.experts
        self.top_k = config.experts_per_token
        self.activation = config.moe_router_activation
        self.need_fp32_gate = config.need_fp32_gate
        self.scaling_factor = float(config.moe_router_scaling_factor)
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_size))

    def forward(
        self,
        hidden_states: torch.Tensor,
        router_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = hidden_states.reshape(-1, self.hidden_size)
        if self.need_fp32_gate:
            logits = F.linear(tokens.float(), self.weight.float())
        else:
            logits = F.linear(tokens, self.weight).float()

        if self.activation == "sigmoid":
            probabilities = torch.sigmoid(logits)
        else:
            probabilities = F.softmax(logits, dim=-1)

        selection = probabilities
        if router_bias is not None:
            selection = selection + router_bias.float()
        _, selected = deterministic_topk(selection, self.top_k, dim=-1)
        weights = probabilities.gather(-1, selected)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.scaling_factor
        return logits, weights, selected


class Step3p5MoE(nn.Module):
    def __init__(
        self,
        config: Step3p5Config,
        routed_limit: float | None = None,
        shared_limit: float | None = None,
    ):
        super().__init__()
        self.router = Step3p5Router(config)
        if config.use_moe_router_bias:
            self.router_bias = nn.Parameter(
                torch.zeros(config.experts, dtype=torch.float32), requires_grad=False
            )
        else:
            self.router_bias = None
        self.experts = Step3p5Experts(config, limit=routed_limit)
        self.shared_experts = Step3p5MLP(
            config,
            intermediate_size=config.share_expert_dim,
            limit=shared_limit,
        )

    def _forward_defused(
        self,
        tokens: torch.Tensor,
        selected: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros_like(tokens)
        for expert_idx in range(self.experts.num_experts):
            slot, token = torch.where(selected.transpose(0, 1) == expert_idx)
            if token.numel() == 0:
                continue
            expert = self.experts.get_submodule(str(expert_idx))
            expert_input = tokens[token]
            gate_out = expert.gate(expert_input)
            up_out = expert.up(expert_input)
            gated = self.experts._apply_gate(torch.cat((gate_out, up_out), dim=-1))
            expert_output = expert.down(gated)
            expert_output = expert_output * weights[token, slot, None].float()
            output[token] = output[token] + expert_output.to(output.dtype)
        return output

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_dim = hidden_states.shape[-1]
        tokens = hidden_states.reshape(-1, hidden_dim)
        _, weights, selected = self.router(tokens, self.router_bias)
        if self.experts._unfused_experts:
            routed = self._forward_defused(tokens, selected, weights)
        else:
            routed = self.experts(tokens, selected, weights)
        routed = routed.reshape_as(hidden_states)
        return routed + self.shared_experts(hidden_states)


class Step3p5Attention(nn.Module):
    def __init__(self, config: Step3p5Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        sliding = self.layer_type == "sliding_attention"
        self.heads = config.sliding_attention_heads if sliding else config.attention_heads
        self.kv_heads = (
            config.sliding_attention_key_value_heads if sliding else config.key_value_heads
        )
        self.head_dim = config.sliding_attention_head_dim if sliding else config.head_dim
        if self.heads % self.kv_heads:
            raise ValueError("Attention heads must be divisible by key-value heads")
        self.num_key_value_groups = self.heads // self.kv_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.sliding_window = config.sliding_window if sliding else None
        self.use_rope = config.use_rope_layers[layer_idx]

        q_width = self.heads * self.head_dim
        kv_width = self.kv_heads * self.head_dim
        self.q = nn.Linear(config.hidden_size, q_width, bias=False)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.out = nn.Linear(q_width, config.hidden_size, bias=False)
        if config.use_qk_norm:
            self.q_norm = Step3p5RMSNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = Step3p5RMSNorm(self.head_dim, config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None
        if config.use_head_wise_attn_gate:
            self.gate = nn.Linear(config.hidden_size, self.heads, bias=False)
        else:
            self.gate = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, length, _ = hidden_states.shape
        query = self.q(hidden_states).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        key = self.k(hidden_states).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        value = self.v(hidden_states).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)
        if self.use_rope:
            query, key = apply_partial_rotary_pos_emb(query, key, *position_embeddings)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)

        attend = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        context, weights = attend(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        if self.gate is not None:
            gate = self.gate(hidden_states).sigmoid()
            context = context * gate.unsqueeze(-1)
        return self.out(context.reshape(batch, length, -1)), weights


class Step3p5DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Step3p5Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Step3p5Attention(config, layer_idx)
        self.input_layernorm = Step3p5RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Step3p5RMSNorm(config.hidden_size, config.rms_norm_eps)

        routed_limit = config.swiglu_limits[layer_idx]
        shared_limit = config.swiglu_limits_shared[layer_idx]
        if config.use_moe and layer_idx in config.moe_layers:
            self.mlp = Step3p5MoE(
                config,
                routed_limit=routed_limit,
                shared_limit=shared_limit,
            )
        else:
            self.mlp = Step3p5MLP(
                config,
                intermediate_size=config.intermediate_size,
                limit=shared_limit,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        attended, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings,
            attention_mask,
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )
        hidden_states = residual + attended
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        return residual + self.mlp(hidden_states)


class Step3p5PreTrainedModel(TypedPreTrainedModel):
    config_class = Step3p5Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Step3p5DecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_flash_attn = False
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _can_compile_fullgraph = False
    _keep_in_fp32_modules_strict = ["router_bias"]
    _can_record_outputs = {
        "hidden_states": Step3p5DecoderLayer,
        "attentions": Step3p5Attention,
        "router_logits": OutputRecorder(Step3p5Router, index=0),
    }

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Step3p5RotaryEmbedding):
            module.reset_frequencies()
        elif isinstance(module, Step3p5Experts):
            for parameter in (module.gate, module.up, module.down):
                init.normal_(parameter, std=self.config.initializer_range)
        elif isinstance(module, Step3p5Router):
            init.normal_(module.weight, std=self.config.initializer_range)
        elif isinstance(module, Step3p5MoE) and module.router_bias is not None:
            init.zeros_(module.router_bias)


class Step3p5Model(Step3p5PreTrainedModel):
    def __init__(self, config: Step3p5Config):
        super().__init__(config)
        if config.layer_types is None:
            raise ValueError("Step3p5 requires an explicit layer_types schedule")
        if len(config.layer_types) < config.layers_hidden:
            raise ValueError("Step3p5 layer_types does not cover every backbone layer")

        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size, padding_idx=self.padding_idx
        )
        self.layers = nn.ModuleList(
            Step3p5DecoderLayer(config, layer_idx)
            for layer_idx in range(config.layers_hidden)
        )
        self.norm = Step3p5RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Step3p5RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        hidden_states = (
            self.token_embedding(input_ids)
            if inputs_embeds is None
            else inputs_embeds
        )
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(
                offset, offset + hidden_states.shape[1], device=hidden_states.device
            ).unsqueeze(0)

        layer_types = self.config.layer_types[: self.config.layers_hidden]
        masks = {}
        angles = {}
        for kind in dict.fromkeys(layer_types):
            mask_builder = (
                create_sliding_window_causal_mask
                if kind == "sliding_attention"
                else create_causal_mask
            )
            masks[kind] = mask_builder(
                self.config,
                hidden_states,
                attention_mask,
                cache,
                position_ids,
            )
            angles[kind] = self.rotary_emb(hidden_states, position_ids, kind)

        for layer, kind in zip(self.layers, layer_types):
            hidden_states = layer(
                hidden_states,
                attention_mask=masks[kind],
                position_ids=position_ids,
                cache=cache,
                position_embeddings=angles[kind],
                **kwargs,
            )
        return MoeModelOutputWithPast(
            last_hidden_state=self.norm(hidden_states),
            cache=cache,
        )


class Step3p5ForCausalLM(Step3p5PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def save_pretrained(self, *args, save_original_format=False, **kwargs):
        return super().save_pretrained(*args, save_original_format=save_original_format, **kwargs)

    def __init__(self, config: Step3p5Config):
        super().__init__(config)
        self.model = Step3p5Model(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep))
        loss = (
            None
            if labels is None
            else self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.vocab_size,
                **kwargs,
            )
        )
        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "Step3p5Attention",
    "Step3p5DecoderLayer",
    "Step3p5ForCausalLM",
    "Step3p5MLP",
    "Step3p5MoE",
    "Step3p5Model",
    "Step3p5PreTrainedModel",
    "Step3p5RMSNorm",
    "Step3p5Config",
    "Step3p5RotaryEmbedding",
]
