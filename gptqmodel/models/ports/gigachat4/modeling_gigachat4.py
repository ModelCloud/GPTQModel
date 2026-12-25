# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent GigaChat 4 modeling on the GPT-QModel 5.26 ABI.

GigaChat 4 combines a gated-delta linear attention layer, MLA full attention
with optional DSA sparse indexing, a gated pre/post RMSNorm stack, and routed
plus shared MoE feed-forward blocks. The standalone MTP layer exposes the
released draft contract without registering draft weights on the backbone.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gptqmodel_torch.mla import deepseek_v3_topk, scaled_index_scores
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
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
    DynamicLayer,
    GenerationMixin,
    GradientCheckpointingLayer,
    LinearAttentionLayer,
    TransformersKwargs,
    Unpack,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    deprecate_kwarg,
    maybe_autocast,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration_gigachat4 import GigaChat4Config


def _attention_backend_name(implementation: str | None) -> str | None:
    return implementation.removeprefix("paged|") if implementation is not None else None


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    row_valid: torch.Tensor | None = None,
    **kwargs: Unpack[TransformersKwargs],
):
    weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        weights = weights + attention_mask
    if row_valid is not None:
        weights = weights.masked_fill(~row_valid, 0.0)
    weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    if row_valid is not None:
        weights = weights.masked_fill(~row_valid, 0.0)
    weights = F.dropout(weights, p=dropout, training=module.training)
    output = torch.matmul(weights, value).transpose(1, 2).contiguous()
    return output, weights


def _causal_allowed(query_len: int, key_len: int, device: torch.device) -> torch.Tensor:
    q_offset = key_len - query_len
    q_idx = torch.arange(query_len, device=device) + q_offset
    k_idx = torch.arange(key_len, device=device)
    allowed = k_idx.unsqueeze(0) <= q_idx.unsqueeze(1)
    return allowed.view(1, 1, query_len, key_len)


def _allowed_from_attention_mask(
    attention_mask: torch.Tensor | None,
    query_len: int,
    key_len: int,
    device: torch.device,
    *,
    sparse: bool,
) -> torch.Tensor:
    if attention_mask is None:
        return _causal_allowed(query_len, key_len, device)
    if not isinstance(attention_mask, torch.Tensor):
        raise TypeError("GigaChat4 attention_mask must be a tensor or None")
    if attention_mask.ndim == 2:
        padding = attention_mask
        if padding.shape[-1] >= key_len:
            padding = padding[:, -key_len:]
        elif padding.shape[-1] != key_len:
            raise ValueError(
                f"2D attention_mask length {padding.shape[-1]} cannot cover {key_len} keys"
            )
        padding_bool = (padding != 0).to(device)
        causal = _causal_allowed(query_len, key_len, device)
        return causal & padding_bool[:, None, None, :]
    if attention_mask.ndim == 4:
        mask = attention_mask[..., :key_len].to(device)
        if mask.dtype == torch.bool:
            return mask
        if mask.dtype.is_floating_point:
            if sparse:
                return mask == 0
            return mask > torch.finfo(mask.dtype).min
        return mask != 0
    raise ValueError(f"Unsupported attention_mask rank {attention_mask.ndim}")


def _sparse_select(scores: torch.Tensor, allowed: torch.Tensor, topk: int) -> torch.Tensor:
    """Stable causal top-k selection with lower-index tie preference."""
    allowed_qk = allowed[:, 0]
    if allowed_qk.shape[0] != scores.shape[0]:
        allowed_qk = allowed_qk.expand(scores.shape[0], -1, -1)
    masked = scores.masked_fill(~allowed_qk, float("-inf"))
    order = torch.argsort(masked, dim=-1, descending=True, stable=True)
    count = min(int(topk), masked.shape[-1])
    selected = order[..., :count]
    selected_mask = torch.zeros_like(allowed_qk)
    selected_mask.scatter_(-1, selected, True)
    return (allowed_qk & selected_mask).unsqueeze(1)


def _additive_mask(allowed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    mask = torch.zeros(allowed.shape, dtype=dtype, device=allowed.device)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    return mask


class GigaChat4RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        values = hidden_states.to(torch.float32)
        values = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * values.to(dtype)


class GigaChat4ZeroCenteredRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = hidden_states.to(torch.float32)
        normalized = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normalized * (1.0 + self.weight.to(torch.float32))).to(hidden_states.dtype)


class _GatedNormProjection(nn.Linear):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        with maybe_autocast(device_type=hidden_states.device.type, enabled=False):
            return F.linear(hidden_states, self.weight.float())


class GigaChat4GatedNorm(GigaChat4RMSNorm):
    """Ordinary gated RMS norm: scaled y and gate stages round to input dtype."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        layernorm_gating_weight: float = 2.0,
    ):
        super().__init__(hidden_size, eps=eps)
        self.layernorm_gating_weight = layernorm_gating_weight
        self.gate_up_projection = _GatedNormProjection(hidden_size, 16, bias=False)
        self.gate_down_projection = _GatedNormProjection(16, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        scaled = super().forward(hidden_states)
        up = self.gate_up_projection(scaled.float()).to(dtype)
        up = F.silu(up.float()).to(dtype)
        gate = self.gate_down_projection(up.float()).to(dtype)
        gate = torch.sigmoid(gate.float()).to(dtype)
        return (scaled.float() * self.layernorm_gating_weight * gate.float()).to(dtype)


class GigaChat4ZeroCenteredGatedNorm(GigaChat4ZeroCenteredRMSNorm):
    """Zero-centered gain with FP32 gating."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        layernorm_gating_weight: float = 2.0,
    ):
        super().__init__(hidden_size, eps=eps)
        self.layernorm_gating_weight = layernorm_gating_weight
        self.gate_up_projection = _GatedNormProjection(hidden_size, 16, bias=False)
        self.gate_down_projection = _GatedNormProjection(16, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        values = hidden_states.to(torch.float32)
        normalized = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + self.eps)
        scaled = normalized * (1.0 + self.weight.to(torch.float32))
        gate = self.gate_down_projection(F.silu(self.gate_up_projection(scaled)))
        output = scaled * self.layernorm_gating_weight * torch.sigmoid(gate)
        return output.to(dtype)


def _build_norm(
    config: GigaChat4Config,
    hidden_size: int,
    *,
    norm_type: str | None = None,
    eps: float | None = None,
) -> nn.Module:
    kind = config.norm_type if norm_type is None else norm_type
    eps = config.rms_norm_eps if eps is None else eps
    if kind == "LlamaRMSNorm":
        return GigaChat4RMSNorm(hidden_size, eps=eps)
    if kind == "ZeroCenteredRMSNorm":
        return GigaChat4ZeroCenteredRMSNorm(hidden_size, eps=eps)
    if kind == "GatedNorm":
        return GigaChat4GatedNorm(
            hidden_size,
            eps=eps,
            layernorm_gating_weight=config.layernorm_gating_weight,
        )
    if kind == "ZeroCenteredGatedNorm":
        return GigaChat4ZeroCenteredGatedNorm(
            hidden_size,
            eps=eps,
            layernorm_gating_weight=config.layernorm_gating_weight,
        )
    raise ValueError(f"Unknown norm type {kind!r}")


class GigaChat4GatedDeltaRMSNorm(nn.Module):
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


class GigaChat4RotaryEmbedding(RotaryEmbedding):
    pass



class GigaChat4TopkRouter(nn.Module):
    def __init__(self, config: GigaChat4Config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(torch.empty(self.n_routed_experts, config.hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_routed_experts))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        with maybe_autocast(device_type=flat.device.type, enabled=False):
            logits = F.linear(flat.float(), self.weight.float())
        weights, indices = deepseek_v3_topk(
            logits,
            self.e_score_correction_bias.to(torch.float32),
            self.n_group,
            self.topk_group,
            self.top_k,
            self.norm_topk_prob,
            self.routed_scaling_factor,
            stable=True,
            inactive_score=-float("inf"),
        )
        return indices, weights


class GigaChat4MLP(nn.Module):
    def __init__(self, config: GigaChat4Config, intermediate_size: int | None = None):
        super().__init__()
        width = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate = nn.Linear(config.hidden_size, width, bias=False)
        self.up = nn.Linear(config.hidden_size, width, bias=False)
        self.down = nn.Linear(width, config.hidden_size, bias=False)
        self.swiglu_limit = float(config.swiglu_limit)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.gate(hidden_states)
        up = self.up(hidden_states)
        if self.swiglu_limit > 0:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
        return self.down(F.silu(gate) * up)


class GigaChat4MoE(nn.Module):
    def __init__(self, config: GigaChat4Config):
        super().__init__()
        self.experts = nn.ModuleList(
            [
                GigaChat4MLP(config, intermediate_size=config.moe_intermediate_size)
                for _ in range(config.n_routed_experts)
            ]
        )
        self.router = GigaChat4TopkRouter(config)
        self.shared_experts = GigaChat4MLP(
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


class GigaChat4Indexer(nn.Module):
    _QUERY_BLOCK_SIZE = 256

    def __init__(self, config: GigaChat4Config, q_input_dim: int):
        super().__init__()
        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk = config.index_topk
        self.q = nn.Linear(q_input_dim, self.num_heads * self.head_dim, bias=False)
        self.k = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = _build_norm(
            config,
            self.head_dim,
            norm_type=config.indexer_norm_type,
            eps=config.indexer_norm_eps,
        )
        self.weights_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)

    def project(
        self,
        q_input: torch.Tensor,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq, _ = hidden_states.shape
        q = self.q(q_input).view(batch, seq, self.num_heads, self.head_dim)
        k = self.k(hidden_states)
        k = self.k_norm(k)
        if cos.size(-1) > 0:
            q = apply_rotary_prefix(q, cos.unsqueeze(2), sin.unsqueeze(2), input_interleaved=False)
            k = apply_rotary_prefix(k, cos, sin, input_interleaved=False)
        weights = self.weights_proj(hidden_states)
        return q, k, weights

    def select(
        self,
        q: torch.Tensor,
        full_key: torch.Tensor,
        weights: torch.Tensor,
        allowed: torch.Tensor,
    ) -> torch.Tensor:
        query = q.to(torch.float32).transpose(1, 2)
        key = full_key.to(torch.float32).unsqueeze(1).transpose(-1, -2)
        batch, query_len = q.shape[:2]
        allowed = allowed.expand(batch, 1, query_len, -1)
        selected = torch.empty_like(allowed)
        # Bound the head-expanded score workspace independently of prompt length.
        for start in range(0, query_len, self._QUERY_BLOCK_SIZE):
            block = slice(start, start + self._QUERY_BLOCK_SIZE)
            dot = torch.matmul(query[:, :, block], key)
            scores = scaled_index_scores(dot, weights[:, block], self.head_dim)
            selected[:, :, block] = _sparse_select(scores, allowed[:, :, block], self.topk)
        return selected


class GigaChat4Attention(nn.Module):
    def __init__(
        self,
        config: GigaChat4Config,
        layer_idx: int,
        *,
        is_dsa: bool | None = None,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = 1
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.qk_head_dim = config.qk_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.num_attention_heads = config.num_attention_heads
        self.rope_interleave = config.rope_interleave
        self.gated_attention = config.gated_attention
        self.q_lora_rank = config.q_lora_rank
        self.is_dsa = config.is_dsa_attention_layer(layer_idx) if is_dsa is None else is_dsa

        q_hidden = config.hidden_size if config.q_lora_rank is None else config.q_lora_rank
        kv_hidden = config.kv_lora_rank
        if config.use_mla_scaling_factor:
            self.alpha_q = math.sqrt(config.hidden_size / q_hidden)
            self.alpha_kv = math.sqrt(config.hidden_size / kv_hidden)
        else:
            self.alpha_q = 1.0
            self.alpha_kv = 1.0

        if config.q_lora_rank is None:
            self.q = nn.Linear(
                config.hidden_size,
                config.num_attention_heads * self.qk_head_dim,
                bias=False,
            )
        else:
            self.q_a_proj = nn.Linear(
                config.hidden_size, config.q_lora_rank, bias=config.attention_bias
            )
            self.q_a_layernorm = _build_norm(config, config.q_lora_rank)
            self.q_b_proj = nn.Linear(
                config.q_lora_rank,
                config.num_attention_heads * self.qk_head_dim,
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
            config.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.out = nn.Linear(
            config.num_attention_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.scaling = yarn_apply_mscale(config.rope_parameters, self.qk_head_dim ** -0.5)
        if self.gated_attention:
            self.gate = nn.Linear(
                config.hidden_size,
                config.num_attention_heads * self.v_head_dim,
                bias=False,
            )
        if self.is_dsa:
            self.indexer = GigaChat4Indexer(config, q_hidden)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_len, _ = hidden_states.shape
        if position_embeddings is None:
            raise ValueError("GigaChat4 attention requires position_embeddings")
        cos, sin = position_embeddings
        backend = _attention_backend_name(self.config._attn_implementation)
        if self.is_dsa and backend not in (None, "eager", "sdpa"):
            raise ValueError(
                f"GigaChat4 sparse attention requires eager or sdpa, got {backend!r}"
            )

        if self.q_lora_rank is None:
            q_input = hidden_states
            q_states = self.alpha_q * self.q(hidden_states)
        else:
            q_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
            q_input = self.alpha_q * q_latent
            q_states = self.q_b_proj(q_input)

        q_states = q_states.view(
            batch_size, seq_len, self.num_attention_heads, self.qk_head_dim
        ).transpose(1, 2)
        q_pass, q_rot = q_states.split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        compressed = self.kv_a_proj_with_mqa(hidden_states)
        k_latent, k_rot = compressed.split(
            [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_latent = self.kv_a_layernorm(k_latent)
        expanded = self.kv_b_proj(self.alpha_kv * k_latent)
        expanded = expanded.view(
            batch_size,
            seq_len,
            self.num_attention_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        ).transpose(1, 2)
        k_pass, value_states = expanded.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        k_rot = k_rot.view(batch_size, seq_len, 1, self.qk_rope_head_dim).transpose(1, 2)

        if cos.size(-1) > 0:
            cos_heads = cos.unsqueeze(1)
            sin_heads = sin.unsqueeze(1)
            q_rot = apply_rotary_prefix(
                q_rot, cos_heads, sin_heads, input_interleaved=self.rope_interleave
            )
            k_rot = apply_rotary_prefix(
                k_rot, cos_heads, sin_heads, input_interleaved=self.rope_interleave
            )
        k_rot = k_rot.expand(-1, self.num_attention_heads, -1, -1)

        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states = torch.cat((k_pass, k_rot), dim=-1)

        if self.is_dsa:
            index_q, index_k, index_weights = self.indexer.project(
                q_input, hidden_states, cos, sin
            )
            if cache is not None:
                # Keep a device-local view through selection. Updating K/V can
                # offload all three cached tensors together.
                full_index_key = cache.update_index_key(index_k, self.layer_idx)
            else:
                full_index_key = index_k

        if cache is not None:
            key_states, value_states = cache.update(
                key_states, value_states, self.layer_idx
            )

        row_valid = None
        if backend != "flex_attention":
            key_len = key_states.shape[-2]
            allowed = _allowed_from_attention_mask(
                attention_mask, seq_len, key_len, query_states.device, sparse=self.is_dsa
            )
            if self.is_dsa:
                if allowed.shape[1] != 1:
                    raise ValueError(
                        "GigaChat4 sparse attention requires a head-broadcast attention mask"
                    )
                allowed = self.indexer.select(index_q, full_index_key, index_weights, allowed)
            row_valid = allowed.any(dim=-1, keepdim=True)
            if attention_mask is not None and attention_mask.ndim == 4 and attention_mask.is_floating_point():
                attention_mask = attention_mask[..., :key_len].to(query_states.device)
                if self.is_dsa:
                    attention_mask = attention_mask.masked_fill(~allowed, -torch.inf)
            else:
                attention_mask = _additive_mask(allowed, query_states.dtype)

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
            row_valid=row_valid,
            scaling=self.scaling,
            **kwargs,
        )
        if row_valid is not None:
            attn_output = attn_output.masked_fill(~row_valid.transpose(1, 2), 0.0)
        attn_output = attn_output.reshape(batch_size, seq_len, -1)
        if self.gated_attention:
            gate = self.gate(hidden_states)
            attn_output = (
                attn_output.to(torch.float32) * torch.sigmoid(gate.to(torch.float32))
            ).to(attn_output.dtype)
        attn_output = self.out(attn_output)
        return attn_output, attn_weights


class GigaChat4GatedDeltaNet(nn.Module):
    def __init__(self, config: GigaChat4Config, layer_idx: int):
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
            self.norm = GigaChat4GatedDeltaRMSNorm(
                self.head_v_dim,
                eps=config.linear_attn_o_norm_eps,
                activation="silu",
                zero_centered=False,
            )
        elif self.gating_type in (
            "gated_rmsnorm_sigmoid",
            "gated_rmsnorm_sigmoid_zero_centered",
        ):
            self.norm = GigaChat4GatedDeltaRMSNorm(
                self.head_v_dim,
                eps=config.linear_attn_o_norm_eps,
                activation="sigmoid",
                zero_centered=self.gating_type == "gated_rmsnorm_sigmoid_zero_centered",
            )
        else:
            self.norm = None

    def _split(self, mixed_qkvz: torch.Tensor, mixed_ba: torch.Tensor):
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

    def _conv(self, mixed: torch.Tensor, cache: Cache | None) -> torch.Tensor:
        context_length = mixed.shape[-1] + self.conv_kernel_size - 1
        if cache is not None:
            mixed = cache.update_conv_state(
                mixed, self.layer_idx, conv_kernel_size=self.conv_kernel_size
            )
            mixed = mixed[..., -context_length:]
        left_padding = context_length - mixed.shape[-1]
        if left_padding:
            mixed = F.pad(mixed, (left_padding, 0))
        return F.silu(self.conv1d(mixed))

    def _apply_output_gate(self, core_attn_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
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
            output = (values.to(torch.float32) * torch.sigmoid(gate.to(torch.float32))).to(
                values.dtype
            )
        return output.reshape(batch, seq, -1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        if attention_mask is not None and attention_mask.ndim == 2:
            padding_mask = attention_mask[:, -hidden_states.shape[1] :, None].to(hidden_states)
            hidden_states = hidden_states * padding_mask
        batch, seq, _ = hidden_states.shape
        history = cache is not None and cache.has_previous_state(self.layer_idx)
        recurrent_state = cache.get_recurrent_state(self.layer_idx) if history else None

        qkvz = self.in_proj_qkvz(hidden_states)
        ba = self.in_proj_ba(hidden_states)
        query, key, value, z, b, a = self._split(qkvz, ba)
        mixed = torch.cat(
            (
                query.reshape(batch, seq, -1),
                key.reshape(batch, seq, -1),
                value.reshape(batch, seq, -1),
            ),
            dim=-1,
        ).transpose(1, 2)
        mixed = self._conv(mixed, cache).transpose(1, 2)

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


class GigaChat4FullAttentionCacheLayer(DynamicLayer):
    def __init__(self):
        super().__init__()
        self.index_keys = None

    def update_index_key(self, index_key: torch.Tensor) -> torch.Tensor:
        if self.index_keys is None:
            self.index_keys = index_key
        else:
            self.index_keys = torch.cat([self.index_keys, index_key], dim=1)
        return self.index_keys

    def offload(self) -> None:
        super().offload()
        if self.index_keys is not None:
            self.index_keys = self.index_keys.to("cpu", non_blocking=True)

    def prefetch(self) -> None:
        super().prefetch()
        if self.is_initialized and self.index_keys is not None and self.index_keys.device != self.device:
            self.index_keys = self.index_keys.to(self.device, non_blocking=True)

    def reset(self) -> None:
        super().reset()
        self.index_keys = None

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        super().reorder_cache(beam_idx)
        if self.index_keys is not None:
            self.index_keys = self.index_keys.index_select(
                0, beam_idx.to(self.index_keys.device)
            )

    def batch_repeat_interleave(self, repeats: int) -> None:
        super().batch_repeat_interleave(repeats)
        if self.index_keys is not None:
            self.index_keys = self.index_keys.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.get_seq_length() > 0:
            super().batch_select_indices(indices.to(self.keys.device))
        if self.index_keys is not None:
            self.index_keys = self.index_keys[indices.to(self.index_keys.device)]

    def crop(self, tokens_to_remove: int) -> None:
        super().crop(tokens_to_remove)
        if self.index_keys is not None and tokens_to_remove != 0:
            self.index_keys = self.index_keys[:, : -abs(tokens_to_remove), :]


class GigaChat4LinearAttentionCacheLayer(LinearAttentionLayer):
    # Gated DeltaNet retains only the final recurrent state of each call.
    is_croppable = False

    def batch_repeat_interleave(self, repeats: int) -> None:
        for state_idx in range(self.number_of_states):
            if self.is_conv_states_initialized[state_idx]:
                self.conv_states[state_idx] = self.conv_states[state_idx].repeat_interleave(repeats, dim=0)
            if self.is_recurrent_states_initialized[state_idx]:
                self.recurrent_states[state_idx] = self.recurrent_states[state_idx].repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        for state_idx in range(self.number_of_states):
            if self.is_conv_states_initialized[state_idx]:
                conv_state = self.conv_states[state_idx]
                self.conv_states[state_idx] = conv_state[indices.to(conv_state.device)]
            if self.is_recurrent_states_initialized[state_idx]:
                recurrent_state = self.recurrent_states[state_idx]
                self.recurrent_states[state_idx] = recurrent_state[indices.to(recurrent_state.device)]


class GigaChat4DynamicCache(DynamicCache):
    def __init__(
        self,
        config: GigaChat4Config,
        offloading: bool = False,
        offload_only_non_sliding: bool = False,
    ):
        self.first_full_attention_layer = next(
            (idx for idx, kind in enumerate(config.layer_types) if kind == "full_attention"), 0
        )
        layers = [
            GigaChat4FullAttentionCacheLayer() if kind == "full_attention" else GigaChat4LinearAttentionCacheLayer()
            for kind in config.layer_types
        ]
        Cache.__init__(
            self,
            layers=layers,
            offloading=offloading,
            offload_only_non_sliding=offload_only_non_sliding,
        )

    def update_index_key(self, index_key: torch.Tensor, layer_idx: int) -> torch.Tensor:
        layer = self.layers[layer_idx]
        if not isinstance(layer, GigaChat4FullAttentionCacheLayer):
            raise ValueError(
                f"Layer {layer_idx} does not own a GigaChat4 sparse index key cache"
            )
        if self.offloading:
            ready = self.prefetch_stream.record_event()
            torch.cuda.current_stream(index_key.device).wait_event(ready)
            layer.prefetch()
        return layer.update_index_key(index_key)

    def get_index_key(self, layer_idx: int) -> torch.Tensor | None:
        layer = self.layers[layer_idx]
        if isinstance(layer, GigaChat4FullAttentionCacheLayer):
            return layer.index_keys
        return None

    def __iter__(self):
        for layer in self.layers:
            if isinstance(layer, GigaChat4FullAttentionCacheLayer):
                yield layer.keys, layer.values, None
            else:
                yield None, None, None

    def get_seq_length(self, layer_idx: int | None = None) -> int:
        if layer_idx is None:
            # The dynamic KV length is available without reading a tensor on the device.
            layer_idx = self.first_full_attention_layer
        return int(super().get_seq_length(layer_idx))

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError(
                "GigaChat4DynamicCache.crop expects zero or a negative token count"
            )
        if tokens_to_remove == 0:
            return
        if not self.is_croppable:
            raise ValueError(
                "GigaChat4DynamicCache cannot roll back linear-attention state; "
                "reset the cache and replay"
            )
        super().crop(tokens_to_remove)

    def activate_past_recording(self, **kwargs) -> None:
        if not self.is_croppable:
            raise ValueError(
                "GigaChat4DynamicCache does not record past states for linear attention; "
                "reset the cache and replay"
            )
        super().activate_past_recording(**kwargs)


class GigaChat4DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: GigaChat4Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.use_pre = config.layernorm_type in {"pre", "pre_post"}
        self.use_post = config.layernorm_type in {"post", "pre_post"}

        if self.layer_type == "full_attention":
            self.self_attn = GigaChat4Attention(config, layer_idx)
        else:
            self.self_attn = GigaChat4GatedDeltaNet(config, layer_idx)

        if layer_idx >= config.first_k_dense_replace:
            self.mlp = GigaChat4MoE(config)
        else:
            self.mlp = GigaChat4MLP(config)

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
                cache=cache,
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


def _mtp_ignore_patterns(config: GigaChat4Config) -> list[str]:
    count = config.num_nextn_predict_layers
    if not count:
        return []
    start = config.layers_hidden
    indices = "|".join(str(index) for index in range(start, start + count))
    return [rf"^model\.layers\.({indices})\."]


class GigaChat4PreTrainedModel(TypedPreTrainedModel):
    config_class = GigaChat4Config
    config: GigaChat4Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["GigaChat4DecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_flash_attn = False
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = False
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": GigaChat4DecoderLayer,
        "attentions": GigaChat4Attention,
    }
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "router.weight"]
    _is_stateful = True

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, GigaChat4TopkRouter):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, GigaChat4ZeroCenteredRMSNorm):
            init.zeros_(module.weight)
        elif isinstance(
            module,
            (GigaChat4RMSNorm, GigaChat4GatedNorm, GigaChat4GatedDeltaRMSNorm),
        ):
            init.ones_(module.weight)
        elif isinstance(module, GigaChat4RotaryEmbedding):
            module.reset_frequencies()



class GigaChat4Model(GigaChat4PreTrainedModel):
    def __init__(self, config: GigaChat4Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            [GigaChat4DecoderLayer(config, index) for index in range(config.layers_hidden)]
        )
        self.norm = _build_norm(config, config.hidden_size)
        self.rotary_emb = GigaChat4RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self._keys_to_ignore_on_load_unexpected = _mtp_ignore_patterns(config)
        self.post_init()
        describe_text_model(self)

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = inherit_module_node(self.token_embedding, value)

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

        active_cache = None
        if use_cache:
            if cache is None:
                active_cache = GigaChat4DynamicCache(config=self.config)
            elif isinstance(cache, GigaChat4DynamicCache):
                active_cache = cache
            else:
                raise TypeError(
                    "GigaChat4 requires a GigaChat4DynamicCache instance, got "
                    f"{type(cache).__name__}"
                )

        if position_ids is None:
            past_seen = active_cache.get_seq_length() if active_cache is not None else 0
            position_range = torch.arange(
                past_seen,
                past_seen + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
            position_ids = position_range.unsqueeze(0)

        if isinstance(attention_mask, dict):
            mask_mapping = attention_mask
        else:
            padding_mask = None
            if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
                padding_mask = attention_mask[:, -inputs_embeds.shape[1] :].contiguous()
            mask_mapping = {"linear_attention": padding_mask}
            if self.config.full_attention_layers:
                mask_mapping["full_attention"] = create_causal_mask(
                    config=self.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache=active_cache,
                    position_ids=position_ids,
                    layer_idx=self.config.full_attention_layers[0],
                    allow_is_causal_skip=False,
                )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=mask_mapping[layer.layer_type],
                position_ids=position_ids,
                cache=active_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=active_cache,
        )


class GigaChat4ForCausalLM(GigaChat4PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config: GigaChat4Config):
        super().__init__(config)
        self._keys_to_ignore_on_load_unexpected = _mtp_ignore_patterns(config)
        self.model = GigaChat4Model(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
        describe_text_model(self)

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = inherit_module_node(self.lm_head, value)

    def _apply_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        cap = self.config.final_logit_softcapping
        if cap is None:
            return logits
        return (torch.tanh(logits.to(torch.float32) / cap) * cap).to(logits.dtype)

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
        logits = self._apply_softcap(logits)
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab,
                **kwargs,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class _GigaChat4SharedHead(nn.Module):
    def __init__(self, config: GigaChat4Config):
        super().__init__()
        self.norm = _build_norm(config, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)


class GigaChat4MTPLayer(nn.Module):
    """Standalone draft layer with the released canonical weight contract."""

    def __init__(self, config: GigaChat4Config):
        super().__init__()
        self.config = config
        self.use_pre = config._use_pre_layernorm
        self.use_post = config._use_post_layernorm
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size, config.pad_token_id
        )
        self.enorm = _build_norm(config, config.hidden_size)
        self.hnorm = _build_norm(config, config.hidden_size)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.input_layernorm = _build_norm(config, config.hidden_size)
        self.post_self_attn_layernorm = _build_norm(config, config.hidden_size)
        self.post_attention_layernorm = _build_norm(config, config.hidden_size)
        self.post_feedforward_layernorm = _build_norm(config, config.hidden_size)
        self.self_attn = GigaChat4Attention(
            config, config.layers_hidden, is_dsa=config.index_topk is not None
        )
        self.mlp = GigaChat4MLP(config)
        self.shared_head = _GigaChat4SharedHead(config)
        self.rotary_emb = GigaChat4RotaryEmbedding(config=config)
        if not any(parameter.device.type == "meta" for parameter in self.parameters()):
            self.reset_parameters()
        describe_text_model(self)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        std = self.config.initializer_range or 0.02
        for module in self.modules():
            if isinstance(module, GigaChat4ZeroCenteredRMSNorm):
                module.weight.zero_()
            elif isinstance(
                module,
                (GigaChat4RMSNorm, GigaChat4GatedNorm, GigaChat4GatedDeltaRMSNorm),
            ):
                module.weight.fill_(1.0)
            elif isinstance(module, (nn.Linear, nn.Conv1d)):
                module.weight.normal_(0.0, std)
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.normal_(0.0, std)
                if module.padding_idx is not None:
                    module.weight[module.padding_idx].zero_()

    def forward(
        self,
        token_ids: torch.LongTensor,
        previous_hidden: torch.Tensor,
        position_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq = token_ids.shape[1]
        if position_ids is None:
            position_ids = torch.arange(seq, device=token_ids.device).unsqueeze(0)
        embedded = self.token_embedding(token_ids)
        combined = torch.cat((self.enorm(embedded), self.hnorm(previous_hidden)), dim=-1)
        hidden = self.eh_proj(combined)
        attention_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=hidden,
            attention_mask=attention_mask,
            cache=None,
            position_ids=position_ids,
            allow_is_causal_skip=False,
        )
        residual = hidden
        if self.use_pre:
            hidden = self.input_layernorm(hidden)
        position_embeddings = self.rotary_emb(hidden, position_ids)
        attn_output, _ = self.self_attn(
            hidden_states=hidden,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=None,
        )
        if self.use_post:
            attn_output = self.post_self_attn_layernorm(attn_output)
        hidden = residual + attn_output
        residual = hidden
        if self.use_pre:
            hidden = self.post_attention_layernorm(hidden)
        hidden = self.mlp(hidden)
        if self.use_post:
            hidden = self.post_feedforward_layernorm(hidden)
        return residual + hidden

    def project_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.shared_head.lm_head(self.shared_head.norm(hidden_states))
        cap = self.config.final_logit_softcapping
        if cap is not None:
            logits = (torch.tanh(logits.to(torch.float32) / cap) * cap).to(logits.dtype)
        return logits


__all__ = [
    "GigaChat4Config",
    "GigaChat4Attention",
    "GigaChat4DecoderLayer",
    "GigaChat4DynamicCache",
    "GigaChat4ForCausalLM",
    "GigaChat4GatedDeltaNet",
    "GigaChat4GatedDeltaRMSNorm",
    "GigaChat4GatedNorm",
    "GigaChat4MTPLayer",
    "GigaChat4Model",
    "GigaChat4PreTrainedModel",
    "GigaChat4RotaryEmbedding",
    "GigaChat4RMSNorm",
    "GigaChat4TopkRouter",
    "GigaChat4ZeroCenteredGatedNorm",
    "GigaChat4ZeroCenteredRMSNorm",
]
