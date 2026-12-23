# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent GigaChat 3.5 modeling on the GPT-QModel 5.26 ABI."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gptqmodel_torch.mla import deepseek_v3_topk
from gptqmodel_torch.nn import apply_rotary_prefix
from gptqmodel_torch.qwen_delta import (
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)

from ..model_entry import TypedPreTrainedModel
from ..rope_parameters import yarn_apply_mscale
from ..rotary import RotaryEmbedding
from ..runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPast,
    Cache,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    TransformersKwargs,
    Unpack,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    create_recurrent_attention_mask,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration_gigachat35 import GigaChat35Config


def _repeat_kv(hidden_states: torch.Tensor, repeats: int) -> torch.Tensor:
    if repeats == 1:
        return hidden_states
    return hidden_states.repeat_interleave(repeats, dim=1)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = _repeat_kv(key, module.num_key_value_groups)
    value_states = _repeat_kv(value, module.num_key_value_groups)
    weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        weights = weights + attention_mask[:, :, :, : key_states.shape[-2]]
    weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=module.training)
    output = torch.matmul(weights, value_states).transpose(1, 2).contiguous()
    return output, weights


class GigaChat35RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        values = hidden_states.to(torch.float32)
        values = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * values.to(dtype)


class GigaChat35ZeroCenteredRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = hidden_states.to(torch.float32)
        normalized = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normalized * (1.0 + self.weight.to(torch.float32))).to(hidden_states.dtype)


class _GatedNormMixin:
    def _init_gate(self, hidden_size: int):
        self.gate_up_projection = nn.Linear(hidden_size, 16, bias=False)
        self.gate_down_projection = nn.Linear(16, hidden_size, bias=False)

    def _gate(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = hidden_states.to(torch.float32)
        gate = F.linear(values, self.gate_up_projection.weight.to(torch.float32))
        gate = F.silu(gate)
        gate = F.linear(gate, self.gate_down_projection.weight.to(torch.float32))
        return (values * self.layernorm_gating_weight * torch.sigmoid(gate)).to(
            hidden_states.dtype
        )


class GigaChat35GatedNorm(GigaChat35RMSNorm, _GatedNormMixin):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        layernorm_gating_weight: float = 2.0,
    ):
        super().__init__(hidden_size, eps=eps)
        self.layernorm_gating_weight = layernorm_gating_weight
        self._init_gate(hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._gate(super().forward(hidden_states))


class GigaChat35ZeroCenteredGatedNorm(GigaChat35ZeroCenteredRMSNorm, _GatedNormMixin):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        layernorm_gating_weight: float = 2.0,
    ):
        super().__init__(hidden_size, eps=eps)
        self.layernorm_gating_weight = layernorm_gating_weight
        self._init_gate(hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._gate(super().forward(hidden_states))


def _build_norm(config: GigaChat35Config, hidden_size: int) -> nn.Module:
    if config.norm_type == "LlamaRMSNorm":
        return GigaChat35RMSNorm(hidden_size, eps=config.rms_norm_eps)
    if config.norm_type == "ZeroCenteredRMSNorm":
        return GigaChat35ZeroCenteredRMSNorm(hidden_size, eps=config.rms_norm_eps)
    if config.norm_type == "GatedNorm":
        return GigaChat35GatedNorm(
            hidden_size,
            eps=config.rms_norm_eps,
            layernorm_gating_weight=config.layernorm_gating_weight,
        )
    if config.norm_type == "ZeroCenteredGatedNorm":
        return GigaChat35ZeroCenteredGatedNorm(
            hidden_size,
            eps=config.rms_norm_eps,
            layernorm_gating_weight=config.layernorm_gating_weight,
        )
    raise ValueError(f"Unknown norm type {config.norm_type!r}")


class GigaChat35GatedDeltaRMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        activation: str = "sigmoid",
        zero_centered: bool = False,
    ):
        super().__init__()
        if activation not in ("silu", "sigmoid"):
            raise ValueError(f"Unsupported activation {activation!r}")
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = activation
        self.zero_centered = zero_centered

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        dtype = hidden_states.dtype
        values = hidden_states.to(torch.float32)
        values = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        weight = self.weight.to(torch.float32)
        if self.zero_centered:
            weight = 1.0 + weight
        values = values * weight
        if gate is not None:
            gate_values = gate.to(torch.float32)
            if self.activation == "silu":
                values = values * F.silu(gate_values)
            else:
                values = values * torch.sigmoid(gate_values)
        return values.to(dtype)


class GigaChat35RotaryEmbedding(RotaryEmbedding):
    pass


class GigaChat35TopkRouter(nn.Module):
    def __init__(self, config: GigaChat35Config):
        super().__init__()
        self.top_k = config.experts_per_token
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(torch.empty(self.n_routed_experts, config.hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_routed_experts))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        logits = F.linear(flat.to(torch.float32), self.weight.to(torch.float32))
        weights, indices = deepseek_v3_topk(
            logits,
            self.e_score_correction_bias.to(torch.float32),
            self.n_group,
            self.topk_group,
            self.top_k,
            self.norm_topk_prob,
            self.routed_scaling_factor,
            stable=False,
        )
        return indices, weights


class GigaChat35MLP(nn.Module):
    def __init__(
        self,
        config: GigaChat35Config,
        intermediate_size: int | None = None,
    ):
        super().__init__()
        width = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate = nn.Linear(config.hidden_size, width, bias=False)
        self.up = nn.Linear(config.hidden_size, width, bias=False)
        self.down = nn.Linear(width, config.hidden_size, bias=False)
        self.swiglu_limit = float(config.swiglu_limit)

    def forward(self, hidden_states: torch.FloatTensor) -> torch.FloatTensor:
        gate = self.gate(hidden_states)
        up = self.up(hidden_states)
        if self.swiglu_limit > 0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
        return self.down(F.silu(gate) * up)


class GigaChat35MoE(nn.Module):
    def __init__(self, config: GigaChat35Config):
        super().__init__()
        self.experts = nn.ModuleList(
            [
                GigaChat35MLP(config, intermediate_size=config.moe_intermediate_size)
                for _ in range(config.n_routed_experts)
            ]
        )
        self.router = GigaChat35TopkRouter(config)
        self.shared_experts = GigaChat35MLP(
            config,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
        )
        self.use_shared_expert_sigmoid = config.use_shared_expert_sigmoid
        if self.use_shared_expert_sigmoid:
            self.shared_expert_sigmoid = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, residuals: torch.Tensor) -> torch.Tensor:
        original_shape = residuals.shape
        flat = residuals.reshape(-1, residuals.shape[-1])
        topk_indices, topk_weights = self.router(residuals)
        combined = torch.zeros_like(flat, dtype=torch.float32)
        topk_weights = topk_weights.to(torch.float32)
        for expert_index, expert in enumerate(self.experts):
            token_indices, slot_indices = torch.where(topk_indices == expert_index)
            if token_indices.numel() == 0:
                continue
            expert_input = flat[token_indices]
            expert_output = expert(expert_input)
            expert_weights = topk_weights[token_indices, slot_indices]
            combined.index_add_(
                0, token_indices, expert_output.to(torch.float32) * expert_weights.unsqueeze(-1)
            )
        routed = combined.to(residuals.dtype).view(*original_shape)
        shared = self.shared_experts(residuals)
        if self.use_shared_expert_sigmoid:
            gate = self.shared_expert_sigmoid(residuals).to(torch.float32)
            shared = (shared.to(torch.float32) * torch.sigmoid(gate)).to(shared.dtype)
        return routed + shared


class GigaChat35Attention(nn.Module):
    def __init__(self, config: GigaChat35Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = config.attention_heads // config.key_value_heads
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.qk_head_dim = config.qk_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.rope_interleave = config.rope_interleave
        self.gated_attention = config.gated_attention

        q_hidden = config.hidden_size if config.q_lora_rank is None else config.q_lora_rank
        kv_hidden = config.hidden_size if config.kv_lora_rank is None else config.kv_lora_rank
        if config.use_mla_scaling_factor:
            self.alpha_q = math.sqrt(config.hidden_size / q_hidden)
            self.alpha_kv = math.sqrt(config.hidden_size / kv_hidden)
        else:
            self.alpha_q = 1.0
            self.alpha_kv = 1.0

        if config.q_lora_rank is None:
            self.q = nn.Linear(
                config.hidden_size,
                config.attention_heads * self.qk_head_dim,
                bias=False,
            )
        else:
            self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=config.attention_bias)
            self.q_a_layernorm = _build_norm(config, config.q_lora_rank)
            self.q_b_proj = nn.Linear(
                config.q_lora_rank,
                config.attention_heads * self.qk_head_dim,
                bias=False,
            )
        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            config.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = _build_norm(config, config.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            config.attention_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.out = nn.Linear(
            config.attention_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.scaling = yarn_apply_mscale(
            config.rope_parameters, self.qk_head_dim ** -0.5
        )
        if self.gated_attention:
            self.gate = nn.Linear(
                config.hidden_size,
                config.attention_heads * self.v_head_dim,
                bias=False,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_len = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_len, -1, self.qk_head_dim)
        key_value_shape = (
            batch_size,
            seq_len,
            -1,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        if self.config.q_lora_rank is None:
            q_states = self.alpha_q * self.q(hidden_states)
        else:
            q_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
            q_states = self.q_b_proj(self.alpha_q * q_latent)
        q_states = q_states.view(query_shape).transpose(1, 2)
        q_pass, q_rot = q_states.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = compressed.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass = self.kv_a_layernorm(k_pass)
        k_pass = (
            self.kv_b_proj(self.alpha_kv * k_pass)
            .view(key_value_shape)
            .transpose(1, 2)
        )
        k_pass, value_states = k_pass.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rot = k_rot.view(batch_size, 1, seq_len, self.qk_rope_head_dim)

        cos, sin = position_embeddings
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q_rot = apply_rotary_prefix(
            q_rot, cos, sin, input_interleaved=self.rope_interleave
        )
        k_rot = apply_rotary_prefix(
            k_rot, cos, sin, input_interleaved=self.rope_interleave
        )
        k_rot = k_rot.expand(-1, k_pass.shape[1], -1, -1)

        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states = torch.cat((k_pass, k_rot), dim=-1)
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx
            )

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(batch_size, seq_len, -1).contiguous()
        if self.gated_attention:
            gate = self.gate(hidden_states)
            attn_output = (
                attn_output.to(torch.float32) * torch.sigmoid(gate.to(torch.float32))
            ).to(attn_output.dtype)
        attn_output = self.out(attn_output)
        return attn_output, attn_weights


class GigaChat35GatedDeltaNet(nn.Module):
    """Gated delta-rule linear attention with causal conv and recurrent state."""

    def __init__(self, config: GigaChat35Config, layer_idx: int):
        super().__init__()

        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.ratio = self.num_v_heads // self.num_k_heads
        self.gating_type = config.linear_gating_type
        self.sigmoid_gate_scale = config.linear_sigmoid_gate_scale

        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )
        self.in_proj_qkvz = nn.Linear(
            self.hidden_size, 2 * self.key_dim + 2 * self.value_dim, bias=False
        )
        self.in_proj_ba = nn.Linear(self.hidden_size, 2 * self.num_v_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads).uniform_(0, 16).log_())
        self.out = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        if self.gating_type == "gated_rmsnorm":
            self.norm = GigaChat35GatedDeltaRMSNorm(
                self.head_v_dim,
                eps=config.linear_attn_o_norm_eps,
                activation="silu",
                zero_centered=False,
            )
        elif self.gating_type == "gated_rmsnorm_sigmoid":
            self.norm = GigaChat35GatedDeltaRMSNorm(
                self.head_v_dim,
                eps=config.linear_attn_o_norm_eps,
                activation="sigmoid",
                zero_centered=False,
            )
        elif self.gating_type == "gated_rmsnorm_sigmoid_zero_centered":
            self.norm = GigaChat35GatedDeltaRMSNorm(
                self.head_v_dim,
                eps=config.linear_attn_o_norm_eps,
                activation="sigmoid",
                zero_centered=True,
            )
        else:
            self.norm = None

    def _split_projection(
        self, mixed_qkvz: torch.Tensor, mixed_ba: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        batch, seq = mixed_qkvz.shape[:2]
        qkvz = mixed_qkvz.view(
            batch,
            seq,
            self.num_k_heads,
            2 * self.head_k_dim + 2 * self.head_v_dim * self.ratio,
        )
        ba = mixed_ba.view(batch, seq, self.num_k_heads, 2 * self.ratio)
        query, key, value, z = qkvz.split(
            [
                self.head_k_dim,
                self.head_k_dim,
                self.head_v_dim * self.ratio,
                self.head_v_dim * self.ratio,
            ],
            dim=-1,
        )
        b, a = ba.split([self.ratio, self.ratio], dim=-1)
        value = value.reshape(batch, seq, self.num_v_heads, self.head_v_dim)
        z = z.reshape(batch, seq, self.num_v_heads, self.head_v_dim)
        b = b.reshape(batch, seq, self.num_v_heads)
        a = a.reshape(batch, seq, self.num_v_heads)
        return query, key, value, z, b, a

    def _conv(self, mixed: torch.Tensor, cache: Cache | None, history: bool) -> torch.Tensor:
        if cache is not None and history:
            full = cache.update_conv_state(
                mixed,
                self.layer_idx,
                conv_kernel_size=self.conv_kernel_size,
            )
            convolved = F.conv1d(
                full.to(self.conv1d.weight.dtype),
                self.conv1d.weight,
                self.conv1d.bias,
                padding=0,
                groups=self.conv_dim,
            )
            return F.silu(convolved[..., -mixed.shape[-1] :])

        if cache is not None:
            cache.update_conv_state(
                mixed,
                self.layer_idx,
                conv_kernel_size=self.conv_kernel_size,
            )
        convolved = self.conv1d(mixed)[..., : mixed.shape[-1]]
        return F.silu(convolved)

    def _apply_output_gate(
        self, core_attn_out: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        batch, seq = core_attn_out.shape[:2]
        if self.gating_type == "gated_rmsnorm":
            output = self.norm(
                core_attn_out.reshape(-1, self.head_v_dim),
                z.reshape(-1, self.head_v_dim),
            )
        elif self.gating_type in (
            "gated_rmsnorm_sigmoid",
            "gated_rmsnorm_sigmoid_zero_centered",
        ):
            output = self.norm(
                core_attn_out.reshape(-1, self.head_v_dim),
                z.reshape(-1, self.head_v_dim),
            )
            if self.sigmoid_gate_scale != 1.0:
                output = output * self.sigmoid_gate_scale
        else:
            values = core_attn_out.reshape(batch, seq, -1)
            gate = z.reshape(batch, seq, -1) * self.sigmoid_gate_scale
            output = (
                values.to(torch.float32) * torch.sigmoid(gate.to(torch.float32))
            ).to(values.dtype)
        return output.reshape(batch, seq, -1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        if attention_mask is not None and attention_mask.ndim == 2:
            hidden_states = hidden_states * attention_mask[:, -hidden_states.shape[1] :, None].to(
                hidden_states.dtype
            )
        batch, seq, _ = hidden_states.shape
        history = cache is not None and cache.has_previous_state(self.layer_idx)
        recurrent_state = cache.get_recurrent_state(self.layer_idx) if history else None

        qkvz = self.in_proj_qkvz(hidden_states)
        ba = self.in_proj_ba(hidden_states)
        query, key, value, z, b, a = self._split_projection(qkvz, ba)
        mixed = torch.cat(
            (
                query.reshape(batch, seq, -1),
                key.reshape(batch, seq, -1),
                value.reshape(batch, seq, -1),
            ),
            dim=-1,
        ).transpose(1, 2)
        mixed = self._conv(mixed, cache, history).transpose(1, 2)

        query, key, value = mixed.split(
            [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch, seq, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch, seq, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch, seq, self.num_v_heads, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.to(torch.float32).exp() * F.softplus(
            a.to(torch.float32) + self.dt_bias.to(torch.float32)
        )
        if self.ratio > 1:
            query = query.repeat_interleave(self.ratio, dim=2)
            key = key.repeat_interleave(self.ratio, dim=2)

        if history and seq == 1:
            core_attn_out, next_state = torch_recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, next_state = torch_chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state if history else None,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
            )
        if cache is not None and next_state is not None:
            cache.update_recurrent_state(next_state, self.layer_idx)

        output = self._apply_output_gate(core_attn_out, z)
        return self.out(output)


class GigaChat35DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: GigaChat35Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.use_pre = config.layernorm_type in {"pre", "pre_post"}
        self.use_post = config.layernorm_type in {"post", "pre_post"}

        if config.layer_types[layer_idx] == "full_attention":
            self.self_attn = GigaChat35Attention(config, layer_idx)
        else:
            self.self_attn = GigaChat35GatedDeltaNet(config, layer_idx)

        if layer_idx >= config.first_k_dense_replace:
            self.mlp = GigaChat35MoE(config)
        else:
            self.mlp = GigaChat35MLP(config)

        self.input_layernorm = GigaChat35RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = GigaChat35RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if self.use_pre:
            self.input_layernorm = _build_norm(config, config.hidden_size)
            self.post_attention_layernorm = _build_norm(config, config.hidden_size)
        if self.use_post:
            self.post_self_attn_layernorm = _build_norm(config, config.hidden_size)
            self.post_feedforward_layernorm = _build_norm(config, config.hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        if self.use_pre:
            hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                **kwargs,
            )
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        if self.use_post:
            hidden_states = self.post_self_attn_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        if self.use_pre:
            hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if self.use_post:
            hidden_states = self.post_feedforward_layernorm(hidden_states)
        return residual + hidden_states


def _mtp_ignore_patterns(config: GigaChat35Config) -> list[str]:
    count = config.num_nextn_predict_layers
    if not count:
        return []
    start = config.layers_hidden
    indices = "|".join(str(index) for index in range(start, start + count))
    return [rf"^model\.layers\.({indices})\."]


class GigaChat35PreTrainedModel(TypedPreTrainedModel):
    config_class = GigaChat35Config
    config: GigaChat35Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["GigaChat35DecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = False
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": GigaChat35DecoderLayer,
        "attentions": GigaChat35Attention,
    }
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "router.weight"]
    _is_stateful = True

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, GigaChat35TopkRouter):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, GigaChat35ZeroCenteredRMSNorm):
            init.zeros_(module.weight)
        elif isinstance(
            module,
            (
                GigaChat35RMSNorm,
                GigaChat35GatedNorm,
                GigaChat35GatedDeltaRMSNorm,
            ),
        ):
            init.ones_(module.weight)
        elif isinstance(module, GigaChat35RotaryEmbedding):
            module.reset_frequencies()


class GigaChat35Model(GigaChat35PreTrainedModel):
    def __init__(self, config: GigaChat35Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            [GigaChat35DecoderLayer(config, index) for index in range(config.layers_hidden)]
        )
        self.norm = _build_norm(config, config.hidden_size)
        self.rotary_emb = GigaChat35RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self._keys_to_ignore_on_load_unexpected = _mtp_ignore_patterns(config)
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
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        if use_cache is None:
            use_cache = self.config.use_cache
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen = int(cache.get_seq_length()) if cache is not None else 0
            position_range = torch.arange(
                past_seen,
                past_seen + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
            position_ids = position_range.unsqueeze(0)

        if isinstance(attention_mask, dict):
            mask_mapping = attention_mask
        else:
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(
                    self.config, inputs_embeds, attention_mask, cache
                ),
            }

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=mask_mapping[layer.layer_type],
                position_ids=position_ids,
                cache=cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=cache,
        )


class GigaChat35ForCausalLM(GigaChat35PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config: GigaChat35Config):
        super().__init__(config)
        self._keys_to_ignore_on_load_unexpected = _mtp_ignore_patterns(config)
        self.model = GigaChat35Model(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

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
    ) -> CausalLMOutputWithPast:
        if use_cache is None:
            use_cache = self.config.use_cache
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(slice_logits_to_keep(hidden_states, logits_to_keep))
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.vocab, **kwargs
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "GigaChat35Config",
    "GigaChat35Attention",
    "GigaChat35DecoderLayer",
    "GigaChat35ForCausalLM",
    "GigaChat35GatedDeltaNet",
    "GigaChat35GatedDeltaRMSNorm",
    "GigaChat35GatedNorm",
    "GigaChat35MLP",
    "GigaChat35MoE",
    "GigaChat35Model",
    "GigaChat35PreTrainedModel",
    "GigaChat35RotaryEmbedding",
    "GigaChat35RMSNorm",
    "GigaChat35TopkRouter",
    "GigaChat35ZeroCenteredGatedNorm",
    "GigaChat35ZeroCenteredRMSNorm",
]
