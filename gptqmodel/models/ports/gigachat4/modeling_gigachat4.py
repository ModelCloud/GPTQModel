# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent GigaChat 4 modeling on the GPT-QModel 5.26 ABI."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from gptqmodel.utils.deterministic_order import deterministic_topk
from gptqmodel_torch.attention import expand_grouped_kv as repeat_kv
from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary_pos_emb, apply_rotary_prefix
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
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        mask = attention_mask[..., : key.shape[-2]]
        if mask.dtype == torch.bool:
            fully_masked = ~mask.any(dim=-1, keepdim=True)
            weights = weights.masked_fill(~mask, -torch.inf)
        else:
            fully_masked = (mask <= torch.finfo(mask.dtype).min).all(dim=-1, keepdim=True)
            weights = weights + mask
        # Softmax on an all-infinite row produces NaNs in the backward pass.
        weights = weights.masked_fill(fully_masked, 0.0)
    weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    if attention_mask is not None:
        weights = weights.masked_fill(fully_masked, 0.0)
    weights = F.dropout(weights, p=dropout, training=module.training)
    output = torch.matmul(weights, value).transpose(1, 2).contiguous()
    return output, weights


class GigaChat4RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        values = hidden_states.float()
        values = values * torch.rsqrt(
            values.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        return self.weight * values.to(dtype)


class GigaChat4ZeroCenteredRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = hidden_states.float()
        normalized = values * torch.rsqrt(
            values.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        return (normalized * (1.0 + self.weight.float())).to(hidden_states.dtype)


class _GigaChat4InputDtypeLinear(nn.Linear):
    """Linear projection that computes in the activation dtype."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        with maybe_autocast(device_type=hidden_states.device.type, enabled=False):
            return F.linear(hidden_states, self.weight.to(dtype))


class _GigaChat4Float32Linear(nn.Linear):
    """Linear projection that computes in FP32."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        with maybe_autocast(device_type=hidden_states.device.type, enabled=False):
            return F.linear(hidden_states.float(), self.weight.float())


class GigaChat4GatedNorm(GigaChat4RMSNorm):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        layernorm_gating_weight: float = 2.0,
    ):
        super().__init__(hidden_size, eps=eps)
        self.layernorm_gating_weight = layernorm_gating_weight
        self.gate_up_projection = _GigaChat4InputDtypeLinear(
            hidden_size, 16, bias=False
        )
        self.gate_down_projection = _GigaChat4InputDtypeLinear(
            16, hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        values = hidden_states.float()
        values = values * torch.rsqrt(
            values.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        normalized = (values * self.weight.float()).to(input_dtype)
        gate = self.gate_up_projection(normalized)
        gate = F.silu(gate.float()).to(input_dtype)
        gate = self.gate_down_projection(gate)
        gate = torch.sigmoid(gate.float()).to(input_dtype)
        return (normalized * self.layernorm_gating_weight * gate).to(input_dtype)


class GigaChat4ZeroCenteredGatedNorm(GigaChat4ZeroCenteredRMSNorm):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        layernorm_gating_weight: float = 2.0,
    ):
        super().__init__(hidden_size, eps=eps)
        self.layernorm_gating_weight = layernorm_gating_weight
        self.gate_up_projection = _GigaChat4Float32Linear(
            hidden_size, 16, bias=False
        )
        self.gate_down_projection = _GigaChat4Float32Linear(
            16, hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = super().forward(hidden_states)
        with maybe_autocast(device_type=hidden_states.device.type, enabled=False):
            gate = self.gate_up_projection(normalized.float())
            gate = F.silu(gate)
            gate = self.gate_down_projection(gate)
            return (
                normalized.float()
                * self.layernorm_gating_weight
                * torch.sigmoid(gate)
            ).to(hidden_states.dtype)


def _build_norm(config: GigaChat4Config, hidden_size: int) -> nn.Module:
    if config.norm_type == "LlamaRMSNorm":
        return GigaChat4RMSNorm(hidden_size, eps=config.rms_norm_eps)
    if config.norm_type == "ZeroCenteredRMSNorm":
        return GigaChat4ZeroCenteredRMSNorm(hidden_size, eps=config.rms_norm_eps)
    if config.norm_type == "GatedNorm":
        return GigaChat4GatedNorm(
            hidden_size,
            eps=config.rms_norm_eps,
            layernorm_gating_weight=config.layernorm_gating_weight,
        )
    if config.norm_type == "ZeroCenteredGatedNorm":
        return GigaChat4ZeroCenteredGatedNorm(
            hidden_size,
            eps=config.rms_norm_eps,
            layernorm_gating_weight=config.layernorm_gating_weight,
        )
    raise ValueError(f"Unknown norm type {config.norm_type!r}")


def _build_indexer_norm(config: GigaChat4Config, hidden_size: int) -> nn.Module:
    if config.indexer_norm_type == "LlamaRMSNorm":
        return GigaChat4RMSNorm(hidden_size, eps=config.indexer_norm_eps)
    if config.indexer_norm_type == "ZeroCenteredRMSNorm":
        return GigaChat4ZeroCenteredRMSNorm(hidden_size, eps=config.indexer_norm_eps)
    if config.indexer_norm_type == "GatedNorm":
        return GigaChat4GatedNorm(
            hidden_size,
            eps=config.indexer_norm_eps,
            layernorm_gating_weight=config.layernorm_gating_weight,
        )
    if config.indexer_norm_type == "ZeroCenteredGatedNorm":
        return GigaChat4ZeroCenteredGatedNorm(
            hidden_size,
            eps=config.indexer_norm_eps,
            layernorm_gating_weight=config.layernorm_gating_weight,
        )
    raise ValueError(f"Unknown indexer norm type {config.indexer_norm_type!r}")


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

    def forward(
        self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None
    ) -> torch.Tensor:
        dtype = hidden_states.dtype
        values = hidden_states.float()
        values = values * torch.rsqrt(
            values.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        weight = self.weight.float()
        if self.zero_centered:
            weight = 1.0 + weight
        values = values * weight
        if gate is not None:
            gate_values = gate.float()
            if self.activation == "silu":
                values = values * F.silu(gate_values)
            else:
                values = values * torch.sigmoid(gate_values)
        return values.to(dtype)


class GigaChat4RotaryEmbedding(RotaryEmbedding):
    pass


class GigaChat4FullAttentionLayer(DynamicLayer):
    def __init__(self):
        super().__init__()
        self.index_keys: torch.Tensor | None = None

    def update_index_k(self, index_k: torch.Tensor) -> torch.Tensor:
        if self.index_keys is None:
            self.index_keys = index_k
        else:
            self.index_keys = torch.cat((self.index_keys, index_k), dim=1)
        return self.index_keys

    def offload(self):
        super().offload()
        if self.index_keys is not None:
            self.index_keys = self.index_keys.to("cpu", non_blocking=True)

    def prefetch(self):
        super().prefetch()
        if self.is_initialized and self.index_keys is not None and self.index_keys.device != self.device:
            self.index_keys = self.index_keys.to(self.device, non_blocking=True)

    def reset(self) -> None:
        super().reset()
        self.index_keys = None

    def crop(self, tokens_to_remove: int) -> None:
        super().crop(tokens_to_remove)
        if tokens_to_remove < 0 and self.index_keys is not None:
            self.index_keys = self.index_keys[:, : -abs(tokens_to_remove), :]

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
        super().batch_select_indices(indices)
        if self.index_keys is not None:
            self.index_keys = self.index_keys.index_select(
                0, indices.to(self.index_keys.device)
            )


class GigaChat4LinearAttentionLayer(LinearAttentionLayer):
    # Gated DeltaNet publishes only the final recurrent state of each forward.
    is_croppable = False

    def batch_repeat_interleave(self, repeats: int) -> None:
        for state_idx in range(self.number_of_states):
            if self.is_conv_states_initialized[state_idx]:
                self.conv_states[state_idx] = self.conv_states[
                    state_idx
                ].repeat_interleave(repeats, dim=0)
            if self.is_recurrent_states_initialized[state_idx]:
                self.recurrent_states[state_idx] = self.recurrent_states[
                    state_idx
                ].repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        for state_idx in range(self.number_of_states):
            if self.is_conv_states_initialized[state_idx]:
                conv_state = self.conv_states[state_idx]
                self.conv_states[state_idx] = conv_state.index_select(
                    0, indices.to(conv_state.device)
                )
            if self.is_recurrent_states_initialized[state_idx]:
                recurrent_state = self.recurrent_states[state_idx]
                self.recurrent_states[state_idx] = recurrent_state.index_select(
                    0, indices.to(recurrent_state.device)
                )


class GigaChat4DynamicCache(DynamicCache):
    def __init__(
        self,
        config: GigaChat4Config,
        offloading: bool = False,
        offload_only_non_sliding: bool = False,
    ):
        self.layer_types = list(config.layer_types)
        self.transformer_layers = [
            index
            for index, kind in enumerate(self.layer_types)
            if kind == "full_attention"
        ]
        layers = [
            (
                GigaChat4FullAttentionLayer()
                if kind == "full_attention"
                else GigaChat4LinearAttentionLayer(number_of_states=1)
            )
            for kind in self.layer_types
        ]
        Cache.__init__(
            self,
            layers=layers,
            offloading=offloading,
            offload_only_non_sliding=offload_only_non_sliding,
        )

    def __iter__(self):
        for layer in self.layers:
            if isinstance(layer, GigaChat4FullAttentionLayer):
                yield layer.keys, layer.values, None
            else:
                yield None, None, None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx not in self.transformer_layers:
            layer_idx = (
                self.transformer_layers[0]
                if self.transformer_layers
                else layer_idx
            )
        value = Cache.get_seq_length(self, layer_idx)
        return int(value) if isinstance(value, torch.Tensor) else value

    def crop(self, tokens_to_remove: int) -> None:
        if not self.is_croppable:
            if tokens_to_remove:
                raise ValueError("GigaChat 4 cache cannot roll back recurrent layers; reset and replay the retained prefix")
            return
        super().crop(tokens_to_remove)

    def activate_past_recording(self, **kwargs):
        if not self.is_croppable:
            raise ValueError("GigaChat 4 cache cannot roll back recurrent layers; reset and replay the retained prefix")
        super().activate_past_recording(**kwargs)

    def update_index_k(self, index_k: torch.Tensor, layer_idx: int) -> torch.Tensor:
        layer = self.layers[layer_idx]
        if not isinstance(layer, GigaChat4FullAttentionLayer):
            raise TypeError(
                f"Layer {layer_idx} does not own a DSA index-key cache"
            )
        if self.offloading:
            torch.cuda.default_stream(index_k.device).wait_stream(self.prefetch_stream)
            # The shared cache prefetches the next layer. Bring the current
            # layer back here as well if it is the only attention layer.
            layer.prefetch()
        return layer.update_index_k(index_k)


class GigaChat4DSAIndexer(nn.Module):
    _Q_BLOCK = 256

    def __init__(self, config: GigaChat4Config):
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        q_input_dim = (
            config.hidden_size if config.q_lora_rank is None else config.q_lora_rank
        )
        self.q = nn.Linear(
            q_input_dim, self.n_heads * self.head_dim, bias=False
        )
        self.k = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = _build_indexer_norm(config, self.head_dim)
        self.weights_proj = nn.Linear(
            config.hidden_size, self.n_heads, bias=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_input: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, seq_len = hidden_states.shape[:-1]
        cos, sin = position_embeddings
        q = self.q(q_input).view(
            batch, seq_len, self.n_heads, self.head_dim
        )
        k = self.k_norm(self.k(hidden_states))
        q_rot, q_pass = torch.split(
            q, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
        )
        k_rot, k_pass = torch.split(
            k, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
        )
        q_rot, k_rot = apply_rotary_pos_emb(
            q_rot.transpose(1, 2), k_rot.unsqueeze(1), cos, sin
        )
        q = torch.cat((q_rot.transpose(1, 2), q_pass), dim=-1)
        k = torch.cat((k_rot.squeeze(1), k_pass), dim=-1)
        weights = self.weights_proj(hidden_states) * self.n_heads**-0.5
        return q, k, weights

    def compute_scores(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        eligible: torch.Tensor,
    ) -> torch.Tensor:
        batch, q_len = q.shape[:2]
        kv_len = k.shape[1]
        scale = self.head_dim**-0.5
        weights = weights.float()
        scores = q.new_empty((batch, q_len, kv_len), dtype=torch.float32)
        for start in range(0, q_len, self._Q_BLOCK):
            q_block = slice(start, min(start + self._Q_BLOCK, q_len))
            logits = F.relu(
                torch.einsum("bqhd,bkd->bqhk", q[:, q_block], k)
            ).float()
            scores[:, q_block] = (
                torch.einsum("bqhk,bqh->bqk", logits, weights[:, q_block])
                * scale
            )
        return scores.masked_fill(~eligible, float("-inf"))

    def build_index_mask(
        self, scores: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        batch, q_len, kv_len = scores.shape
        topk = min(self.index_topk, kv_len)
        top_scores, top_indices = deterministic_topk(scores, topk, dim=-1)
        selected = torch.where(
            top_scores > float("-inf"),
            torch.zeros_like(top_scores, dtype=dtype),
            torch.full_like(top_scores, -torch.inf, dtype=dtype),
        )
        mask = scores.new_full((batch, q_len, kv_len), -torch.inf, dtype=dtype)
        mask.scatter_(-1, top_indices, selected)
        return mask.unsqueeze(1)


class GigaChat4TopkRouter(nn.Module):
    def __init__(self, config: GigaChat4Config):
        super().__init__()
        self.top_k = config.experts_per_token
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(
            torch.empty(self.n_routed_experts, config.hidden_size)
        )
        self.register_buffer(
            "e_score_correction_bias", torch.zeros(self.n_routed_experts)
        )

    def _topk_indices(self, scores: torch.Tensor) -> torch.Tensor:
        choice = scores + self.e_score_correction_bias.float().unsqueeze(0)
        grouped = choice.reshape(
            -1, self.n_group, self.n_routed_experts // self.n_group
        )
        group_top = deterministic_topk(
            grouped, min(2, grouped.shape[-1]), dim=-1
        )[0]
        group_scores = group_top.sum(dim=-1)
        group_indices = deterministic_topk(
            group_scores, min(self.topk_group, self.n_group), dim=-1
        )[1]
        group_mask = torch.zeros_like(group_scores).scatter_(
            1, group_indices, 1.0
        )
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(
                -1,
                self.n_group,
                self.n_routed_experts // self.n_group,
            )
            .reshape(-1, self.n_routed_experts)
        )
        choice = choice.masked_fill(score_mask == 0, 0.0)
        return deterministic_topk(
            choice, min(self.top_k, self.n_routed_experts), dim=-1
        )[1]

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        with maybe_autocast(device_type=flat.device.type, enabled=False):
            logits = F.linear(flat.float(), self.weight.float())
        scores = torch.sigmoid(logits)
        indices = self._topk_indices(scores)
        weights = scores.gather(1, indices)
        if self.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.routed_scaling_factor
        return indices, weights


class GigaChat4MLP(nn.Module):
    def __init__(
        self, config: GigaChat4Config, intermediate_size: int | None = None
    ):
        super().__init__()
        width = (
            config.intermediate_size
            if intermediate_size is None
            else intermediate_size
        )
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
                GigaChat4MLP(
                    config, intermediate_size=config.moe_intermediate_size
                )
                for _ in range(config.n_routed_experts)
            ]
        )
        self.router = GigaChat4TopkRouter(config)
        self.shared_experts = GigaChat4MLP(
            config,
            intermediate_size=config.moe_intermediate_size
            * config.n_shared_experts,
        )
        self.use_shared_expert_sigmoid = config.use_shared_expert_sigmoid
        if self.use_shared_expert_sigmoid:
            self.shared_expert_sigmoid = nn.Linear(
                config.hidden_size, 1, bias=False
            )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        original_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        topk_indices, topk_weights = self.router(hidden_states)
        combined = torch.zeros_like(flat, dtype=torch.float32)
        topk_weights = topk_weights.float()
        for expert_index, expert in enumerate(self.experts):
            token_indices, slot_indices = torch.where(
                topk_indices == expert_index
            )
            if token_indices.numel() == 0:
                continue
            expert_output = expert(flat[token_indices])
            expert_weights = topk_weights[token_indices, slot_indices]
            combined.index_add_(
                0,
                token_indices,
                expert_output.float() * expert_weights.unsqueeze(-1),
            )
        routed = combined.to(hidden_states.dtype).view(*original_shape)
        shared = self.shared_experts(hidden_states)
        if self.use_shared_expert_sigmoid:
            gate = self.shared_expert_sigmoid(hidden_states).float()
            shared = (shared.float() * torch.sigmoid(gate)).to(shared.dtype)
        return routed + shared


class GigaChat4Attention(nn.Module):
    def __init__(
        self,
        config: GigaChat4Config,
        layer_idx: int,
        *,
        force_dsa: bool = False,
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = (
            config.attention_heads // config.key_value_heads
        )
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.qk_head_dim = config.qk_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.rope_interleave = config.rope_interleave
        self.gated_attention = config.gated_attention

        q_hidden = (
            config.hidden_size
            if config.q_lora_rank is None
            else config.q_lora_rank
        )
        kv_hidden = (
            config.hidden_size
            if config.kv_lora_rank is None
            else config.kv_lora_rank
        )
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
            self.q_a_proj = nn.Linear(
                config.hidden_size,
                config.q_lora_rank,
                bias=config.attention_bias,
            )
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
            config.attention_heads
            * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.out = nn.Linear(
            config.attention_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.scaling = yarn_apply_mscale(
            config.rope_parameters, self.qk_head_dim**-0.5
        )
        self.use_dsa = force_dsa or config.is_dsa_attention_layer(layer_idx)
        if self.use_dsa:
            self.indexer = GigaChat4DSAIndexer(config)
        if self.gated_attention:
            self.gate = nn.Linear(
                config.hidden_size,
                config.attention_heads * self.v_head_dim,
                bias=False,
            )

    def _dsa_attention_mask(
        self,
        hidden_states: torch.Tensor,
        q_input: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None,
        position_ids: torch.LongTensor | None,
        kv_len: int,
    ) -> torch.Tensor:
        if self.config._attn_implementation not in ("eager", "sdpa", None):
            raise ValueError(
                "DSA top-k attention builds an additive attention mask and supports only "
                f"eager/sdpa attention implementations, got {self.config._attn_implementation}"
            )
        idx_q, idx_k, idx_w = self.indexer(
            hidden_states, q_input, position_embeddings
        )
        if cache is not None:
            if not isinstance(cache, GigaChat4DynamicCache):
                raise TypeError(
                    "DSA layers with use_cache=True require GigaChat4DynamicCache, "
                    f"got {type(cache).__name__}"
                )
            idx_k = cache.update_index_k(idx_k, self.layer_idx)
        idx_k = idx_k[:, :kv_len]
        batch, q_len = idx_q.shape[:2]
        base_mask = (
            attention_mask[:, :, :, :kv_len]
            if attention_mask is not None
            else None
        )
        if base_mask is None:
            key_positions = torch.arange(kv_len, device=idx_q.device)
            if position_ids is None:
                query_positions = torch.arange(
                    kv_len - q_len, kv_len, device=idx_q.device
                ).unsqueeze(0)
            else:
                query_positions = position_ids[:, -q_len:]
            eligible = (
                key_positions[None, None, :] <= query_positions[:, :, None]
            ).expand(batch, -1, -1)
        elif base_mask.dtype == torch.bool:
            eligible = base_mask[:, 0]
        else:
            eligible = base_mask[:, 0] == 0
        scores = self.indexer.compute_scores(idx_q, idx_k, idx_w, eligible)
        dsa_mask = self.indexer.build_index_mask(scores, idx_q.dtype)
        if base_mask is not None:
            if base_mask.dtype == torch.bool:
                dsa_mask = dsa_mask.masked_fill(~base_mask, -torch.inf)
            else:
                dsa_mask = base_mask + dsa_mask
        return dsa_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Cache | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_dsa and self.config._attn_implementation not in (
            "eager",
            "sdpa",
            None,
        ):
            raise ValueError(
                "DSA top-k attention builds an additive attention mask and supports only "
                f"eager/sdpa attention implementations, got {self.config._attn_implementation}"
            )
        batch_size, seq_len = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_len, -1, self.qk_head_dim)
        key_value_shape = (
            batch_size,
            seq_len,
            -1,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        if self.config.q_lora_rank is None:
            dsa_q_input = hidden_states
            q_states = self.alpha_q * self.q(hidden_states)
        else:
            q_latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
            dsa_q_input = self.alpha_q * q_latent
            q_states = self.q_b_proj(dsa_q_input)
        q_states = q_states.view(query_shape).transpose(1, 2)
        q_pass, q_rot = q_states.split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        compressed = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = compressed.split(
            [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_pass = self.kv_a_layernorm(k_pass)
        k_pass = (
            self.kv_b_proj(self.alpha_kv * k_pass)
            .view(key_value_shape)
            .transpose(1, 2)
        )
        k_pass, value_states = k_pass.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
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
        if self.use_dsa:
            kv_len = key_states.shape[-2]
            if cache is not None:
                kv_len += cache.get_seq_length(self.layer_idx)
            # Append and consume index keys before the KV update offloads all
            # three tensors together.
            attention_mask = self._dsa_attention_mask(
                hidden_states,
                dsa_q_input,
                position_embeddings,
                attention_mask,
                cache,
                position_ids,
                kv_len,
            )
        if cache is not None:
            key_states, value_states = cache.update(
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
                attn_output.float() * torch.sigmoid(gate.float())
            ).to(attn_output.dtype)
        attn_output = self.out(attn_output)
        return attn_output, attn_weights


class GigaChat4GatedDeltaNet(nn.Module):
    """Gated delta-rule linear attention with causal convolution and state."""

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
            self.hidden_size,
            2 * self.key_dim + 2 * self.value_dim,
            bias=False,
        )
        self.in_proj_ba = nn.Linear(
            self.hidden_size, 2 * self.num_v_heads, bias=False
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(
            torch.empty(self.num_v_heads).uniform_(0, 16).log_()
        )
        self.out = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        if self.gating_type == "gated_rmsnorm":
            self.norm = GigaChat4GatedDeltaRMSNorm(
                self.head_v_dim,
                eps=config.linear_attn_o_norm_eps,
                activation="silu",
                zero_centered=False,
            )
        elif self.gating_type == "gated_rmsnorm_sigmoid":
            self.norm = GigaChat4GatedDeltaRMSNorm(
                self.head_v_dim,
                eps=config.linear_attn_o_norm_eps,
                activation="sigmoid",
                zero_centered=False,
            )
        elif self.gating_type == "gated_rmsnorm_sigmoid_zero_centered":
            self.norm = GigaChat4GatedDeltaRMSNorm(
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

    def _conv(self, mixed: torch.Tensor, cache: Cache | None) -> torch.Tensor:
        context_length = mixed.shape[-1] + self.conv_kernel_size - 1
        if cache is not None:
            mixed = cache.update_conv_state(
                mixed,
                self.layer_idx,
                conv_kernel_size=self.conv_kernel_size,
            )
            mixed = mixed[..., -context_length:]
        left_padding = context_length - mixed.shape[-1]
        if left_padding:
            mixed = F.pad(mixed, (left_padding, 0))
        return F.silu(self.conv1d(mixed))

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
                values.float() * torch.sigmoid(gate.float())
            ).to(values.dtype)
        return output.reshape(batch, seq, -1)

    @staticmethod
    def _apply_padding_mask(
        hidden_states: torch.Tensor, attention_mask: torch.Tensor | None
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        if attention_mask is not None and attention_mask.ndim == 2:
            if attention_mask.shape[1] > seq_len:
                attention_mask = attention_mask[:, -seq_len:]
            if attention_mask.shape[1] == seq_len:
                hidden_states = hidden_states * attention_mask[:, :, None].to(
                    hidden_states.dtype
                )
        return hidden_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        hidden_states = self._apply_padding_mask(
            hidden_states, attention_mask
        )
        batch, seq, _ = hidden_states.shape
        history = (
            cache is not None
            and cache.has_previous_state(self.layer_idx)
        )
        recurrent_state = (
            cache.get_recurrent_state(self.layer_idx) if history else None
        )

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
        mixed = self._conv(mixed, cache).transpose(1, 2)

        query, key, value = mixed.split(
            [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch, seq, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch, seq, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch, seq, self.num_v_heads, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(
            a.float() + self.dt_bias.float()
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


class GigaChat4DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: GigaChat4Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.use_pre = config._use_pre_layernorm
        self.use_post = config._use_post_layernorm

        if self.layer_type == "full_attention":
            self.self_attn = GigaChat4Attention(config, layer_idx)
        else:
            self.self_attn = GigaChat4GatedDeltaNet(config, layer_idx)

        if layer_idx >= config.first_k_dense_replace:
            self.mlp = GigaChat4MoE(config)
        else:
            self.mlp = GigaChat4MLP(config)

        self.input_layernorm = GigaChat4RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = GigaChat4RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if self.use_pre:
            self.input_layernorm = _build_norm(config, config.hidden_size)
            self.post_attention_layernorm = _build_norm(
                config, config.hidden_size
            )
        if self.use_post:
            self.post_self_attn_layernorm = _build_norm(
                config, config.hidden_size
            )
            self.post_feedforward_layernorm = _build_norm(
                config, config.hidden_size
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor | None:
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
    # Released layers use DSA, which materializes a top-k attention mask and
    # therefore supports only eager/SDPA. Keep flash disabled so loaders do not
    # auto-select an incompatible backend.
    _supports_flash_attn = False
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = False
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": GigaChat4DecoderLayer,
        "attentions": GigaChat4Attention,
    }
    _keep_in_fp32_modules_strict = [
        "e_score_correction_bias",
        "router.weight",
    ]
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
            (
                GigaChat4RMSNorm,
                GigaChat4GatedNorm,
                GigaChat4GatedDeltaRMSNorm,
            ),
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
            [
                GigaChat4DecoderLayer(config, index)
                for index in range(config.layers_hidden)
            ]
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
        if use_cache:
            if cache is None:
                cache = GigaChat4DynamicCache(self.config)
            elif not isinstance(cache, GigaChat4DynamicCache):
                raise TypeError(
                    "cache must be a GigaChat4DynamicCache when use_cache is enabled"
                )
        else:
            cache = None

        if position_ids is None:
            past_seen = int(cache.get_seq_length()) if cache is not None else 0
            position_ids = torch.arange(
                past_seen,
                past_seen + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            ).unsqueeze(0)

        if isinstance(attention_mask, dict):
            mask_mapping = attention_mask
        else:
            padding_mask = None
            if (
                isinstance(attention_mask, torch.Tensor)
                and attention_mask.ndim == 2
            ):
                padding_mask = attention_mask[
                    :, -inputs_embeds.shape[1] :
                ].contiguous()
            mask_mapping = {"linear_attention": padding_mask}
            if self.config.full_attention_layers:
                mask_mapping["full_attention"] = create_causal_mask(
                    config=self.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache=cache,
                    position_ids=position_ids,
                    allow_is_causal_skip=False,
                )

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


class GigaChat4ForCausalLM(GigaChat4PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config: GigaChat4Config):
        super().__init__(config)
        self._keys_to_ignore_on_load_unexpected = _mtp_ignore_patterns(config)
        self.model = GigaChat4Model(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab, bias=False
        )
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
            return_dict=True,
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
        if self.config.final_logit_softcapping is not None:
            logits_dtype = logits.dtype
            cap = float(self.config.final_logit_softcapping)
            logits = (
                torch.tanh(logits.float() / cap) * cap
            ).to(logits_dtype)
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


class GigaChat4SharedHead(nn.Module):
    def __init__(self, config: GigaChat4Config):
        super().__init__()
        self.norm = _build_norm(config, config.hidden_size)
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.norm(hidden_states))


class GigaChat4MTPLayer(nn.Module):
    """Standalone SGLang-style MTP draft layer for released layer 32."""

    def __init__(self, config: GigaChat4Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size, config.pad_token_id
        )
        self.enorm = _build_norm(config, config.hidden_size)
        self.hnorm = _build_norm(config, config.hidden_size)
        self.eh_proj = nn.Linear(
            config.hidden_size * 2, config.hidden_size, bias=False
        )
        self.input_layernorm = _build_norm(config, config.hidden_size)
        self.post_self_attn_layernorm = _build_norm(
            config, config.hidden_size
        )
        self.post_attention_layernorm = _build_norm(
            config, config.hidden_size
        )
        self.post_feedforward_layernorm = _build_norm(
            config, config.hidden_size
        )
        self.self_attn = GigaChat4Attention(
            config,
            config.layers_hidden,
            force_dsa=config.index_topk is not None,
        )
        self.mlp = GigaChat4MLP(config)
        self.shared_head = GigaChat4SharedHead(config)
        self.rotary_emb = GigaChat4RotaryEmbedding(config=config)

    def project_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.shared_head(hidden_states)
        if self.config.final_logit_softcapping is not None:
            logits_dtype = logits.dtype
            cap = float(self.config.final_logit_softcapping)
            logits = (
                torch.tanh(logits.float() / cap) * cap
            ).to(logits_dtype)
        return logits

    def forward(
        self,
        token_ids: torch.LongTensor,
        previous_hidden: torch.Tensor,
        position_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        next_embedding = self.token_embedding(token_ids)
        combined = torch.cat(
            (self.enorm(next_embedding), self.hnorm(previous_hidden)), dim=-1
        )
        hidden_states = self.eh_proj(combined)
        if position_ids is None:
            position_ids = torch.arange(
                hidden_states.shape[1], device=hidden_states.device
            ).unsqueeze(0)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            cache=None,
            position_ids=position_ids,
            allow_is_causal_skip=False,
        )

        residual = hidden_states
        if self.config._use_pre_layernorm:
            hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=causal_mask,
            position_ids=position_ids,
            cache=None,
            position_embeddings=position_embeddings,
        )
        if self.config._use_post_layernorm:
            hidden_states = self.post_self_attn_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        if self.config._use_pre_layernorm:
            hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if self.config._use_post_layernorm:
            hidden_states = self.post_feedforward_layernorm(hidden_states)
        return residual + hidden_states


__all__ = [
    "GigaChat4Config",
    "GigaChat4Attention",
    "GigaChat4DecoderLayer",
    "GigaChat4ForCausalLM",
    "GigaChat4GatedDeltaNet",
    "GigaChat4GatedDeltaRMSNorm",
    "GigaChat4GatedNorm",
    "GigaChat4MTPLayer",
    "GigaChat4MLP",
    "GigaChat4MoE",
    "GigaChat4Model",
    "GigaChat4PreTrainedModel",
    "GigaChat4RotaryEmbedding",
    "GigaChat4DSAIndexer",
    "GigaChat4DynamicCache",
    "GigaChat4FullAttentionLayer",
    "GigaChat4LinearAttentionLayer",
    "GigaChat4RMSNorm",
    "GigaChat4TopkRouter",
    "GigaChat4ZeroCenteredGatedNorm",
    "GigaChat4ZeroCenteredRMSNorm",
]
