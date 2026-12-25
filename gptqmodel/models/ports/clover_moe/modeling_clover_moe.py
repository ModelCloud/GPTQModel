# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned Clover block-diffusion MoE modeling code."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary_prefix

from ..model_entry import TypedPreTrainedModel
from ..rotary import RotaryEmbedding
from ..runtime import (
    BaseModelOutputWithPast,
    Cache,
    CausalLMOutputWithPast,
    GenerateDecoderOnlyOutput,
    GenerationMixin,
    GradientCheckpointingLayer,
    slice_logits_to_keep,
    use_experts_implementation,
)
from ..runtime import (
    initialization as init,
)
from .configuration_clover_moe import CloverMoeConfig
from .generation_clover_moe import CloverGenerationConfig


_MASK_LITERAL = "<|mask|>"


class CloverRMSNorm(nn.Module):
    """RMS normalization with an offset gain except on the linear output norm."""

    def __init__(self, width: int, eps: float, *, offset: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width) if offset else torch.ones(width))
        self.eps = float(eps)
        self.offset = offset

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        source = hidden_states.float()
        normalized = source * torch.rsqrt(
            source.square().mean(-1, keepdim=True) + self.eps
        )
        gain = self.weight.float() + 1.0 if self.offset else self.weight.float()
        return (normalized * gain).to(hidden_states.dtype)


class CloverLinearCacheLayer:
    def __init__(
        self,
        conv: torch.Tensor | None = None,
        ssm: torch.Tensor | None = None,
    ):
        self.conv = conv
        self.ssm = ssm

    @property
    def conv_state(self) -> torch.Tensor | None:
        return self.conv

    @property
    def recurrent_state(self) -> torch.Tensor | None:
        return self.ssm


class CloverFullAttentionCacheLayer:
    def __init__(
        self,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
    ):
        self.key = key
        self.value = value

    @property
    def keys(self) -> torch.Tensor | None:
        return self.key

    @property
    def values(self) -> torch.Tensor | None:
        return self.value


class CloverCache(Cache):
    """Per-layer recurrent/KV cache with a physical-column mask."""

    def __init__(
        self,
        config: CloverMoeConfig | None = None,
        *,
        layers: list | None = None,
        mask: torch.Tensor | None = None,
    ):
        if layers is None:
            if config is None:
                layers = []
            else:
                layers = [
                    CloverLinearCacheLayer()
                    if layer_type == "linear_attention"
                    else CloverFullAttentionCacheLayer()
                    for layer_type in config.layer_types
                ]
        super().__init__(layers=layers)
        self.mask = mask

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self.mask is None:
            return 0
        return int(self.mask.shape[1])

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        prefix = self.get_seq_length()
        return prefix + query_length, 0

    def snapshot(self) -> dict[str, torch.Tensor]:
        values: dict[str, torch.Tensor] = {}
        for index, layer in enumerate(self.layers):
            if isinstance(layer, CloverLinearCacheLayer):
                if layer.conv is not None:
                    values[f"layer{index}.conv"] = layer.conv.clone()
                if layer.ssm is not None:
                    values[f"layer{index}.ssm"] = layer.ssm.clone()
            else:
                if layer.key is not None:
                    values[f"layer{index}.key"] = layer.key.clone()
                if layer.value is not None:
                    values[f"layer{index}.value"] = layer.value.clone()
        if self.mask is not None:
            values["mask"] = self.mask.clone()
        return values


class CloverLinearAttention(nn.Module):
    def __init__(self, config: CloverMoeConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.key_heads = config.linear_num_key_heads
        self.value_heads = config.linear_num_value_heads
        self.key_dim = config.linear_key_head_dim
        self.value_dim = config.linear_value_head_dim
        self.key_width = self.key_heads * self.key_dim
        self.value_width = self.value_heads * self.value_dim
        self.conv_width = 2 * self.key_width + self.value_width
        self.kernel = config.linear_conv_kernel_dim
        self.eps = config.rms_norm_eps
        self.head_repeats = self.value_heads // self.key_heads

        self.fused_qkv = nn.Linear(self.hidden_size, self.conv_width, bias=False)
        self.gate = nn.Linear(self.hidden_size, self.value_width, bias=False)
        self.decay = nn.Linear(self.hidden_size, self.value_heads, bias=False)
        self.update_rate = nn.Linear(self.hidden_size, self.value_heads, bias=False)
        self.out = nn.Linear(self.value_width, self.hidden_size, bias=False)
        self.o_norm = CloverRMSNorm(self.value_dim, self.eps, offset=False)
        self.conv = nn.Conv1d(
            self.conv_width,
            self.conv_width,
            self.kernel,
            groups=self.conv_width,
            bias=False,
        )
        self.log_decay = nn.Parameter(torch.zeros(self.value_heads))
        self.decay_bias = nn.Parameter(torch.ones(self.value_heads))
        self.conv_right_weight = nn.Parameter(
            torch.zeros(self.conv_width, 1, max(0, self.kernel - 1))
        )
        self.bd_softmax_logit_scale = nn.Parameter(torch.full((self.value_heads,), 10.0))
        self.bd_softmax_history_bias = nn.Parameter(torch.full((self.value_heads,), 5.0))
        self.bd_softmax_history_c = nn.Parameter(torch.full((self.value_heads,), 1.0))

    def _left_convolution_commit(
        self,
        raw: torch.Tensor,
        mask: torch.Tensor,
        history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, channels = raw.shape
        window = self.kernel - 1
        ranks = mask.long().cumsum(dim=1) - 1
        compact = raw.new_zeros(batch, length, channels)
        compact = compact.scatter_add(
            1,
            ranks.clamp(0, length - 1).unsqueeze(-1).expand(-1, -1, channels),
            raw * mask[..., None],
        )
        sequence = torch.cat((history.transpose(1, 2), compact), dim=1)
        convolved = F.conv1d(
            sequence.transpose(1, 2),
            self.conv.weight,
            groups=self.conv_width,
        ).transpose(1, 2)
        gathered = convolved.gather(
            1,
            ranks.clamp(0, length - 1).unsqueeze(-1).expand(-1, -1, channels),
        )
        result = gathered * mask[..., None]

        valid_count = mask.long().sum(dim=1)
        indices = valid_count[:, None] + torch.arange(
            window, device=raw.device, dtype=torch.long
        )[None, :]
        next_history = sequence.gather(
            1,
            indices.unsqueeze(-1).expand(-1, -1, channels),
        ).transpose(1, 2)
        return result, next_history

    def _left_convolution_preview(
        self,
        raw: torch.Tensor,
        mask: torch.Tensor,
        history: torch.Tensor,
    ) -> torch.Tensor:
        batch, length, channels = raw.shape
        masked_raw = raw * mask[..., None]
        sequence = torch.cat((history.transpose(1, 2), masked_raw), dim=1)
        convolved = F.conv1d(
            sequence.transpose(1, 2),
            self.conv.weight,
            groups=self.conv_width,
        ).transpose(1, 2)
        right = self.conv_right_weight[:, 0, :]
        for distance in range(1, self.kernel):
            if distance >= length:
                break
            convolved[:, : length - distance, :] = (
                convolved[:, : length - distance, :]
                + masked_raw[:, distance:, :]
                * right[:, distance - 1].unsqueeze(0).unsqueeze(0)
            )
        return convolved * mask[..., None]

    def _preview_values(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        state: torch.Tensor,
        mask: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        batch, length = mask.shape
        values = torch.zeros(
            batch,
            length,
            self.value_heads,
            self.value_dim,
            dtype=dtype,
            device=q.device,
        )
        logit_scale = self.bd_softmax_logit_scale.float()
        history_bias = self.bd_softmax_history_bias.float()
        history_c = self.bd_softmax_history_c.float()
        for row in range(batch):
            valid = torch.nonzero(mask[row], as_tuple=False).flatten()
            count = valid.numel()
            if count == 0:
                continue
            keys = k[row, valid].float()
            vals = v[row, valid].float()
            queries = q[row, valid].float()
            local = torch.einsum("ihd,jhd->hij", queries, keys)
            local = local * logit_scale[:, None, None]
            history_logit = history_bias + history_c * math.log(max(count, 1) / 32.0)
            history_logits = history_logit[:, None, None].expand(-1, count, 1)
            logits = torch.cat((local, history_logits), dim=-1)
            weights = logits.softmax(dim=-1)
            history_values = (
                torch.einsum("hvd,ihd->hiv", state[row].float(), queries)
                / math.sqrt(self.key_dim)
            )
            current_values = torch.einsum(
                "hij,jhv->hiv", weights[:, :, :count], vals
            )
            mixed = current_values + weights[:, :, count, None] * history_values
            values[row, valid] = mixed.permute(1, 0, 2).to(dtype)
        return values

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        cache_layer: CloverLinearCacheLayer | None = None,
        preview: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, length, _ = hidden_states.shape
        dtype = hidden_states.dtype
        raw = self.fused_qkv(hidden_states)
        if cache_layer is None or cache_layer.conv is None:
            history = raw.new_zeros(batch, self.conv_width, max(0, self.kernel - 1))
        else:
            history = cache_layer.conv
        if cache_layer is None or cache_layer.ssm is None:
            state = torch.zeros(
                batch,
                self.value_heads,
                self.value_dim,
                self.key_dim,
                dtype=torch.float32,
                device=raw.device,
            )
        else:
            state = cache_layer.ssm

        if preview:
            conv = self._left_convolution_preview(raw, attention_mask, history)
            next_conv = history
            next_state = state
        else:
            conv, next_conv = self._left_convolution_commit(
                raw, attention_mask, history
            )
        convolved = F.silu(conv * attention_mask[..., None])
        q_raw = convolved[..., : self.key_width].reshape(
            batch, length, self.key_heads, self.key_dim
        )
        k_raw = convolved[..., self.key_width : 2 * self.key_width].reshape(
            batch, length, self.key_heads, self.key_dim
        )
        v_raw = convolved[..., 2 * self.key_width :].reshape(
            batch, length, self.value_heads, self.value_dim
        )
        q = q_raw / torch.sqrt(q_raw.square().sum(-1, keepdim=True) + 1e-6)
        k = k_raw / torch.sqrt(k_raw.square().sum(-1, keepdim=True) + 1e-6)
        q = q.repeat_interleave(self.head_repeats, dim=2)
        k = k.repeat_interleave(self.head_repeats, dim=2)
        z = self.gate(hidden_states).reshape(
            batch, length, self.value_heads, self.value_dim
        )

        if preview:
            values = self._preview_values(
                q, k, v_raw, state, attention_mask, dtype
            )
        else:
            a = self.decay(hidden_states)
            b = self.update_rate(hidden_states)
            values = torch.zeros(
                batch,
                length,
                self.value_heads,
                self.value_dim,
                dtype=dtype,
                device=hidden_states.device,
            )
            decay_scale = torch.exp(self.log_decay.float())
            bias = self.decay_bias.float()
            for position in range(length):
                valid = attention_mask[:, position]
                decay = torch.exp(
                    -decay_scale * F.softplus(a[:, position].float() + bias)
                )
                decayed = state * decay[:, :, None, None]
                key = k[:, position].float()
                value = v_raw[:, position].float()
                key_value = torch.matmul(
                    decayed, key.unsqueeze(-1)
                ).squeeze(-1)
                beta = torch.sigmoid(b[:, position].float())
                updated = decayed + (
                    beta[:, :, None, None]
                    * (value - key_value).unsqueeze(-1)
                    * key.unsqueeze(-2)
                )
                query = q[:, position].float()
                output = torch.matmul(
                    updated, query.unsqueeze(-1)
                ).squeeze(-1)
                output = output / math.sqrt(self.key_dim)
                state = torch.where(
                    valid[:, None, None, None], updated, state
                )
                values[:, position] = torch.where(
                    valid[:, None, None],
                    output,
                    torch.zeros_like(output),
                ).to(dtype)
            next_state = state

        normalized = values.float() * torch.rsqrt(
            values.float().square().mean(-1, keepdim=True) + self.eps
        )
        normalized = normalized * self.o_norm.weight.float()
        normalized = normalized * F.silu(z.float())
        projected = self.out(
            normalized.to(dtype).reshape(batch, length, self.value_width)
        )
        return projected, (next_conv, next_state)


class CloverAttention(nn.Module):
    def __init__(self, config: CloverMoeConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.attention_heads
        self.num_key_value_heads = config.key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_bias = config.attention_bias
        self.q = nn.Linear(
            self.hidden_size,
            2 * self.num_heads * self.head_dim,
            bias=self.attention_bias,
        )
        self.k = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=self.attention_bias,
        )
        self.v = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=self.attention_bias,
        )
        self.out = nn.Linear(
            self.num_heads * self.head_dim,
            self.hidden_size,
            bias=self.attention_bias,
        )
        self.q_norm = CloverRMSNorm(self.head_dim, config.rms_norm_eps, offset=True)
        self.k_norm = CloverRMSNorm(self.head_dim, config.rms_norm_eps, offset=True)

    def _attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        allowed: torch.Tensor,
        query_valid: torch.Tensor,
    ) -> torch.Tensor:
        key = key.repeat_interleave(self.num_key_value_groups, dim=1)
        value = value.repeat_interleave(self.num_key_value_groups, dim=1)
        row_valid = query_valid & allowed.any(dim=-1)
        if self.config.attention_backend == "eager":
            scores = (
                torch.einsum("bhtd,bhkd->bhtk", query.float(), key.float())
                * self.scaling
            )
            scores = scores.masked_fill(~allowed[:, None, :, :], float("-inf"))
            # A fully masked softmax row produces NaN gradients even when its
            # attention output is zeroed below.
            scores = scores.masked_fill(~row_valid[:, None, :, None], 0.0)
            weights = scores.softmax(dim=-1)
            output = torch.einsum("bhtk,bhkd->bhtd", weights, value.float())
        else:
            output = F.scaled_dot_product_attention(
                query.float(),
                key.float(),
                value.float(),
                attn_mask=allowed[:, None, :, :],
            )
        output = torch.where(
            row_valid[:, None, :, None],
            output,
            torch.zeros_like(output),
        )
        return output.to(query.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
        *,
        cache_layer: CloverFullAttentionCacheLayer | None = None,
        prefix_mask: torch.Tensor | None = None,
        preview: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, torch.Tensor | None]]:
        batch, length, _ = hidden_states.shape
        qg = self.q(hidden_states).view(
            batch, length, self.num_heads, 2 * self.head_dim
        )
        query, gate = qg.chunk(2, dim=-1)
        key = self.k(hidden_states).view(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        value = self.v(hidden_states).view(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        query = self.q_norm(query).transpose(1, 2)
        key = self.k_norm(key).transpose(1, 2)
        value = value.transpose(1, 2)
        cos, sin = position_embeddings
        query = apply_rotary_prefix(query, cos.unsqueeze(1), sin.unsqueeze(1))
        key = apply_rotary_prefix(key, cos.unsqueeze(1), sin.unsqueeze(1))

        old_key = None if cache_layer is None else cache_layer.key
        old_value = None if cache_layer is None else cache_layer.value
        if old_key is None:
            prefix_length = 0
            all_key = key
            all_value = value
            if prefix_mask is not None and prefix_mask.shape[1]:
                raise ValueError("cache prefix mask provided without key state")
        else:
            prefix_length = old_key.shape[-2]
            if prefix_mask is None or prefix_mask.shape[1] != prefix_length:
                raise ValueError("cache prefix mask must match cached key length")
            all_key = torch.cat((old_key, key), dim=2)
            all_value = torch.cat((old_value, value), dim=2)

        total = prefix_length + length
        allowed = torch.zeros(
            batch,
            length,
            total,
            dtype=torch.bool,
            device=hidden_states.device,
        )
        if prefix_length:
            allowed[:, :, :prefix_length] = prefix_mask[:, None, :]
        if preview:
            current_allowed = attention_mask[:, None, :].expand(
                batch, length, length
            )
        else:
            causal = torch.tril(
                torch.ones(
                    length,
                    length,
                    dtype=torch.bool,
                    device=hidden_states.device,
                )
            )
            current_allowed = attention_mask[:, None, :] & causal[None, :, :]
        allowed[:, :, prefix_length:] = current_allowed

        output = self._attention(
            query,
            all_key,
            all_value,
            allowed,
            attention_mask,
        )
        output = output.transpose(1, 2) * gate.sigmoid()
        output = self.out(output.reshape(batch, length, -1))
        if preview:
            return output, (old_key, old_value)
        return output, (all_key, all_value)


class CloverMLP(nn.Module):
    def __init__(self, config: CloverMoeConfig, intermediate_size: int):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.up = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(hidden_states)) * self.up(hidden_states))


@use_experts_implementation
class CloverExperts(nn.Module):
    def __init__(self, config: CloverMoeConfig):
        super().__init__()
        self.config = config
        self.num_experts = config.experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = F.silu
        self.fused_gate_up = nn.Parameter(
            torch.empty(
                self.num_experts,
                2 * self.intermediate_dim,
                self.hidden_dim,
            )
        )
        self.down = nn.Parameter(
            torch.empty(
                self.num_experts,
                self.hidden_dim,
                self.intermediate_dim,
            )
        )

    @property
    def gate_up_proj(self) -> nn.Parameter:
        return self.fused_gate_up

    @property
    def down_proj(self) -> nn.Parameter:
        return self.down

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros_like(hidden_states, dtype=torch.float32)
        flat = hidden_states.float()
        weights = top_k_weights.float()
        slots = top_k_index.transpose(0, 1)
        for expert in range(self.num_experts):
            ranks, tokens = torch.where(slots == expert)
            if tokens.numel() == 0:
                continue
            projected = F.linear(
                flat[tokens], self.fused_gate_up[expert].float()
            )
            gate, up = projected.chunk(2, dim=-1)
            hidden = (F.silu(gate) * up).to(hidden_states.dtype)
            down = F.linear(hidden.float(), self.down[expert].float())
            contribution = (
                down * weights[tokens, ranks].unsqueeze(-1)
            ).to(hidden_states.dtype)
            output.index_add_(0, tokens, contribution.float())
        return output.to(hidden_states.dtype)


class CloverMoEBlock(nn.Module):
    def __init__(self, config: CloverMoeConfig):
        super().__init__()
        self.config = config
        self.router = nn.Linear(config.hidden_size, config.experts, bias=False)
        self.experts = CloverExperts(config)
        if config.shared_experts > 0:
            self.shared_expert = CloverMLP(
                config, config.shared_expert_intermediate_size
            )
            self.shared_expert_gate = nn.Linear(
                config.hidden_size, 1, bias=False
            )

    def _restrict_coreset(
        self,
        logits: torch.Tensor,
        attention_mask: torch.Tensor,
        batch: int,
        length: int,
        experts: int,
    ) -> torch.Tensor:
        logits_3d = logits.view(batch, length, experts)
        probabilities = logits_3d.softmax(dim=-1)
        top_indices = torch.argsort(
            logits_3d, dim=-1, descending=True, stable=True
        )[..., : self.config.experts_per_token]
        selected = probabilities.gather(-1, top_indices)
        selected = selected * attention_mask[..., None].to(selected.dtype)
        totals = torch.zeros(
            batch,
            experts,
            dtype=probabilities.dtype,
            device=probabilities.device,
        )
        totals.scatter_add_(
            1,
            top_indices.reshape(batch, -1),
            selected.reshape(batch, -1),
        )
        totals = totals / totals.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        order = torch.argsort(totals, dim=-1, descending=True, stable=True)
        ordered_totals = totals.gather(1, order)
        preceding = ordered_totals.cumsum(dim=-1) - ordered_totals
        allowed_sorted = (
            torch.arange(experts, device=totals.device).unsqueeze(0) == 0
        ) | (preceding < self.config.moe_block_coreset_top_p)
        allowed = torch.zeros_like(totals, dtype=torch.bool).scatter_(
            1, order, allowed_sorted
        )
        disallowed = (~allowed)[:, None, :]
        valid = attention_mask[:, :, None]
        negative = torch.full_like(logits_3d, float("-inf"))
        logits_3d = torch.where(valid & disallowed, negative, logits_3d)
        return logits_3d.reshape(-1, experts)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        preview: bool = False,
    ) -> torch.Tensor:
        batch, length, hidden = hidden_states.shape
        flat = hidden_states.reshape(-1, hidden)
        logits = F.linear(flat.float(), self.router.weight.float())
        if preview and self.config.moe_block_coreset_enabled:
            logits = self._restrict_coreset(
                logits,
                attention_mask,
                batch,
                length,
                self.config.experts,
            )
        selected = torch.argsort(
            logits, dim=-1, descending=True, stable=True
        )[..., : self.config.experts_per_token]
        weights = torch.gather(logits, -1, selected).softmax(dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        output = self.experts(flat, selected, weights)
        if self.config.shared_experts > 0:
            shared = self.shared_expert(flat) * self.shared_expert_gate(
                flat
            ).sigmoid()
            output = output + shared
        return output.reshape(batch, length, hidden)


class CloverDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: CloverMoeConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.self_attn = CloverLinearAttention(config)
        else:
            self.self_attn = CloverAttention(config, layer_idx)
        self.mlp = CloverMoEBlock(config)
        self.input_layernorm = CloverRMSNorm(
            config.hidden_size, config.rms_norm_eps, offset=True
        )
        self.post_attention_layernorm = CloverRMSNorm(
            config.hidden_size, config.rms_norm_eps, offset=True
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids=None,
        use_cache=None,
        cache_layer=None,
        prefix_mask: torch.Tensor | None = None,
        preview: bool = False,
    ) -> tuple[torch.Tensor, tuple]:
        del position_ids, use_cache
        if attention_mask.dtype != torch.bool:
            attention_mask = attention_mask.to(torch.bool)
        residual = hidden_states
        normalized = self.input_layernorm(hidden_states)
        if self.block_type == "linear_attention":
            attention_output, state = self.self_attn(
                normalized,
                attention_mask,
                cache_layer=cache_layer,
                preview=preview,
            )
        else:
            attention_output, state = self.self_attn(
                normalized,
                position_embeddings,
                attention_mask,
                cache_layer=cache_layer,
                prefix_mask=prefix_mask,
                preview=preview,
            )
        hidden_states = residual + attention_output
        residual = hidden_states
        normalized = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(
            normalized, attention_mask, preview=preview
        )
        return hidden_states, state


class CloverMoePreTrainedModel(TypedPreTrainedModel):
    config_class = CloverMoeConfig
    base_model_prefix = "model"
    _supports_sdpa = True
    _supports_attention_backend = True
    _no_split_modules = ["CloverDecoderLayer"]

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        return False

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range or 0.02
        if isinstance(module, CloverRMSNorm):
            if module.offset:
                init.zeros_(module.weight)
            else:
                init.ones_(module.weight)
            return
        if isinstance(module, CloverExperts):
            init.normal_(module.fused_gate_up, std=std)
            init.normal_(module.down, std=std)
            return
        if isinstance(module, CloverLinearAttention):
            init.zeros_(module.log_decay)
            init.ones_(module.decay_bias)
            init.zeros_(module.conv_right_weight)
            init.constant_(module.bd_softmax_logit_scale, 10.0)
            init.constant_(module.bd_softmax_history_bias, 5.0)
            init.constant_(module.bd_softmax_history_c, 1.0)
            return
        super()._init_weights(module)


class CloverModelOutput(BaseModelOutputWithPast):
    @property
    def past_key_values(self):
        return self.cache


class CloverCausalLMOutput(CausalLMOutputWithPast):
    @property
    def past_key_values(self):
        return self.cache


def _stop_ids(value) -> list[int]:
    if value is None:
        return []
    if isinstance(value, bool):
        raise ValueError("stop token IDs must be integers")
    if isinstance(value, int):
        return [value]
    if isinstance(value, torch.Tensor):
        if value.ndim != 1 or value.is_floating_point() or value.dtype == torch.bool:
            raise ValueError("stop token IDs must be an integer vector")
        return [int(item) for item in value.tolist()]
    if isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError("stop token IDs must be integers")
            result.append(item)
        return result
    raise ValueError("stop token IDs must be an integer or an integer sequence")


def _validate_id(value, vocab_size: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer token ID")
    if not 0 <= value < vocab_size:
        raise ValueError(f"{name} is outside the vocabulary")
    return value


def _validate_number(
    value,
    name: str,
    *,
    low: float | None = None,
    high: float | None = None,
    low_inclusive: bool = True,
    high_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if low is not None:
        invalid = value < low if low_inclusive else value <= low
        if invalid:
            raise ValueError(f"{name} is outside its supported range")
    if high is not None:
        invalid = value > high if high_inclusive else value >= high
        if invalid:
            raise ValueError(f"{name} is outside its supported range")
    return value


def _validate_int(
    value,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} is below its supported range")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} is above its supported range")
    return value


def _ramp_fraction(position: int, start: int, window: int) -> float:
    return min(1.0, max(0.0, (position - start) / window))


def _penalize_logits(
    logits: torch.Tensor,
    emitted: list[int],
    *,
    presence: float,
    frequency: float,
    repetition: float,
    length_strength: float,
    length_start: int,
    length_window: int,
    think_strength: float,
    think_start: int,
    think_window: int,
    think_id: int | None,
    stops: tuple[int, ...],
    pad_token_id: int,
    response_position: int,
    block_tokens: list[int],
) -> torch.Tensor:
    penalized = logits.clone().float()
    vocab_size = penalized.numel()
    counts: dict[int, int] = {}
    for token in emitted:
        if 0 <= token < vocab_size:
            counts[token] = counts.get(token, 0) + 1
    seen = set(counts)
    if presence != 0.0 or frequency != 0.0:
        for token, count in counts.items():
            penalized[token] = penalized[token] - count * frequency - presence
    if repetition != 1.0:
        for token in seen:
            if penalized[token].item() < 0.0:
                penalized[token] = penalized[token] * repetition
            else:
                penalized[token] = penalized[token] / repetition
    if length_strength > 0.0:
        fraction = _ramp_fraction(
            response_position, length_start, length_window
        )
        if fraction > 0.0:
            length_stops = set(stops)
            length_stops.add(pad_token_id)
            for token in length_stops:
                if 0 <= token < vocab_size:
                    penalized[token] = (
                        penalized[token] + length_strength * fraction
                    )
    if think_strength > 0.0 and think_id is not None:
        visible = think_id in seen or think_id in block_tokens
        if not visible:
            fraction = _ramp_fraction(
                response_position, think_start, think_window
            )
            if fraction > 0.0 and 0 <= think_id < vocab_size:
                penalized[think_id] = (
                    penalized[think_id] + think_strength * fraction
                )
    return penalized


class CloverMoeModel(CloverMoePreTrainedModel):
    def __init__(self,
        config: CloverMoeConfig,
    ):
        super().__init__(config)
        self.vocab_size = config.vocab
        self.token_embedding = nn.Embedding(
            config.vocab,
            config.hidden_size,
            padding_idx=config.pad_token_id,
        )
        self.layers = nn.ModuleList(
            [
                CloverDecoderLayer(config, index)
                for index in range(config.layers_hidden)
            ]
        )
        self.norm = CloverRMSNorm(
            config.hidden_size, config.rms_norm_eps, offset=True
        )
        self.rotary_emb = RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()
        describe_text_model(self)

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.token_embedding = inherit_module_node(self.token_embedding, value)

    def _prepare_cache(
        self,
        cache,
        batch: int,
    ) -> tuple[CloverCache | None, torch.Tensor | None, int]:
        if cache is not None and not isinstance(cache, CloverCache):
            raise TypeError("cache must be a CloverCache")
        if cache is None:
            return None, None, 0
        prefix_mask = cache.mask
        if prefix_mask is not None:
            if prefix_mask.ndim != 2 or prefix_mask.shape[0] != batch:
                raise ValueError("cache batch size does not match inputs")
            prefix_mask = prefix_mask.to(torch.bool)
        for layer in cache.layers:
            if isinstance(layer, CloverLinearCacheLayer):
                for state in (layer.conv, layer.ssm):
                    if state is not None and state.shape[0] != batch:
                        raise ValueError("cache batch size does not match inputs")
            else:
                for state in (layer.key, layer.value):
                    if state is not None and state.shape[0] != batch:
                        raise ValueError("cache batch size does not match inputs")
        prefix_length = 0 if prefix_mask is None else prefix_mask.shape[1]
        return cache, prefix_mask, prefix_length

    def _prepare_mask(
        self,
        attention_mask,
        batch: int,
        length: int,
        prefix_mask: torch.Tensor | None,
        prefix_length: int,
        device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if attention_mask is None:
            current = torch.ones(batch, length, dtype=torch.bool, device=device)
            full = (
                current
                if prefix_mask is None
                else torch.cat((prefix_mask, current), dim=1)
            )
            return current, full
        if not isinstance(attention_mask, torch.Tensor):
            raise ValueError("attention_mask must be a tensor")
        else:
            attention_mask = attention_mask.to(device=device)
        if attention_mask.ndim != 2 or attention_mask.shape[0] != batch:
            raise ValueError("attention_mask must have shape [batch, time]")
        if attention_mask.dtype != torch.bool:
            if attention_mask.is_floating_point() and not torch.isfinite(attention_mask).all():
                raise ValueError("attention_mask must contain finite 0/1 values")
            if not ((attention_mask == 0) | (attention_mask == 1)).all():
                raise ValueError("attention_mask must contain 0/1 values")
        if (
            prefix_mask is not None
            and attention_mask.shape[1] == prefix_length + length
        ):
            mask = attention_mask.to(torch.bool)
            if not torch.equal(mask[:, :prefix_length], prefix_mask):
                raise ValueError("cached prefix mask changed")
            current = mask[:, prefix_length:]
            full = mask
        elif attention_mask.shape[1] == length:
            current = attention_mask.to(torch.bool)
            full = (
                current
                if prefix_mask is None
                else torch.cat((prefix_mask, current), dim=1)
            )
        else:
            raise ValueError("attention_mask has an invalid time dimension")
        return current, full

    def _prepare_positions(
        self,
        position_ids,
        full_mask: torch.Tensor,
        current_mask: torch.Tensor,
        prefix_length: int,
        batch: int,
        length: int,
        device,
    ) -> torch.Tensor:
        if position_ids is None:
            cumulative = full_mask.long().cumsum(dim=1) - 1
            positions = torch.where(
                full_mask, cumulative, torch.zeros_like(cumulative)
            )
            positions = positions[:, prefix_length:]
        else:
            if not isinstance(position_ids, torch.Tensor):
                position_ids = torch.as_tensor(position_ids, device=device)
            else:
                position_ids = position_ids.to(device=device)
            if position_ids.ndim != 2 or position_ids.shape != (batch, length):
                raise ValueError("position_ids must have shape [batch, time]")
            if position_ids.dtype not in (
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                raise ValueError("position_ids must contain integers")
            positions = position_ids.long()
        valid_positions = positions[current_mask]
        if valid_positions.numel():
            if (valid_positions < 0).any() or (
                valid_positions >= self.config.max_position_embeddings
            ).any():
                raise ValueError("valid positions must be within the context limit")
        return positions

    def _forward(
        self,
        mode: str,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        past_key_values=None,
    ) -> CloverModelOutput:
        if cache is not None and past_key_values is not None:
            raise TypeError("Specify only one of cache and past_key_values")
        if cache is None and past_key_values is not None:
            cache = past_key_values
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if input_ids is not None:
            if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
                raise ValueError("input_ids must be a rank-two token matrix")
            if input_ids.dtype == torch.bool or input_ids.is_floating_point():
                raise ValueError("input_ids must contain integer token IDs")
            if (input_ids < 0).any() or (input_ids >= self.vocab_size).any():
                raise ValueError("input_ids contains an out-of-vocabulary token ID")
            if input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
                raise ValueError("input_ids must be nonempty")
            batch, length = input_ids.shape
            hidden_states = self.token_embedding(input_ids)
        else:
            if (
                not isinstance(inputs_embeds, torch.Tensor)
                or inputs_embeds.ndim != 3
            ):
                raise ValueError(
                    "inputs_embeds must have shape [batch, time, hidden]"
                )
            batch, length, width = inputs_embeds.shape
            if (
                batch == 0
                or length == 0
                or width != self.config.hidden_size
            ):
                raise ValueError(
                    "inputs_embeds must be nonempty with the configured width"
                )
            hidden_states = inputs_embeds

        if mode == "preview" and self.config.block_size % length:
            raise ValueError("preview time must divide the configured block width")
        if mode not in {"commit", "preview"}:
            raise ValueError("unsupported cache mode")

        cache, prefix_mask, prefix_length = self._prepare_cache(cache, batch)
        current_mask, full_mask = self._prepare_mask(
            attention_mask,
            batch,
            length,
            prefix_mask,
            prefix_length,
            hidden_states.device,
        )
        positions = self._prepare_positions(
            position_ids,
            full_mask,
            current_mask,
            prefix_length,
            batch,
            length,
            hidden_states.device,
        )
        position_embeddings = self.rotary_emb(hidden_states, positions)

        if use_cache is None:
            use_cache = self.config.use_cache
        output_cache = None
        if mode == "preview":
            if use_cache:
                output_cache = cache
        elif use_cache:
            output_cache = CloverCache(self.config)

        for index, layer in enumerate(self.layers):
            old_layer = None if cache is None else cache.layers[index]
            hidden_states, state = layer(
                hidden_states,
                attention_mask=current_mask,
                position_embeddings=position_embeddings,
                cache_layer=old_layer,
                prefix_mask=prefix_mask,
                preview=(mode == "preview"),
            )
            if output_cache is not None and mode == "commit":
                target = output_cache.layers[index]
                if layer.block_type == "linear_attention":
                    target.conv, target.ssm = state
                else:
                    target.key, target.value = state

        normalized = self.norm(hidden_states)
        if output_cache is not None and mode == "commit":
            output_cache.mask = full_mask
        return CloverModelOutput(
            last_hidden_state=normalized,
            cache=output_cache,
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        past_key_values=None,
        labels=None,
    ) -> CloverModelOutput:
        if labels is not None:
            raise NotImplementedError("Clover does not expose loss computation")
        return self._forward(
            "commit",
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            past_key_values=past_key_values,
        )

    def commit(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        past_key_values=None,
        labels=None,
    ) -> CloverModelOutput:
        if labels is not None:
            raise NotImplementedError("Clover does not expose loss computation")
        return self._forward(
            "commit",
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            past_key_values=past_key_values,
        )

    def preview(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        past_key_values=None,
        labels=None,
    ) -> CloverModelOutput:
        if labels is not None:
            raise NotImplementedError("Clover does not expose loss computation")
        return self._forward(
            "preview",
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            past_key_values=past_key_values,
        )


class CloverMoeModelLM(CloverMoePreTrainedModel, GenerationMixin):
    config_class = CloverMoeConfig
    base_model_prefix = "model"
    generation_config_class = CloverGenerationConfig
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self,
        config: CloverMoeConfig,
    ):
        super().__init__(config)
        self.model = CloverMoeModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()
        describe_text_model(self)

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.set_input_embeddings(value)

    def set_output_embeddings(self, value: nn.Module) -> None:
        self.lm_head = inherit_module_node(self.lm_head, value)

    def _lm_forward(
        self,
        mode: str,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        past_key_values=None,
        labels=None,
        logits_to_keep=None,
    ) -> CloverCausalLMOutput:
        if labels is not None:
            raise NotImplementedError("Clover does not expose loss computation")
        output = self.model._forward(
            mode,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            past_key_values=past_key_values,
        )
        hidden = output.last_hidden_state
        if logits_to_keep is not None:
            hidden = slice_logits_to_keep(hidden, logits_to_keep)
        return CloverCausalLMOutput(
            logits=self.lm_head(hidden),
            cache=output.cache,
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        past_key_values=None,
        labels=None,
        logits_to_keep=None,
    ) -> CloverCausalLMOutput:
        return self._lm_forward(
            "commit",
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            past_key_values=past_key_values,
            labels=labels,
            logits_to_keep=logits_to_keep,
        )

    def commit(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        past_key_values=None,
        labels=None,
        logits_to_keep=None,
    ) -> CloverCausalLMOutput:
        return self._lm_forward(
            "commit",
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            past_key_values=past_key_values,
            labels=labels,
            logits_to_keep=logits_to_keep,
        )

    def preview(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        past_key_values=None,
        labels=None,
        logits_to_keep=None,
    ) -> CloverCausalLMOutput:
        return self._lm_forward(
            "preview",
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            past_key_values=past_key_values,
            labels=labels,
            logits_to_keep=logits_to_keep,
        )

    def adjust_generation_fn(
        self,
        generation_config,
        from_auto_class,
        from_pipeline,
        pretrained_model_name_or_path,
        cache_dir,
        force_download,
        proxies,
        local_files_only,
        token,
        revision,
        subfolder,
        trust_remote_code,
        **kwargs,
    ):
        del trust_remote_code
        if generation_config is not None:
            self.generation_config = self.generation_config_class.from_dict(
                generation_config.to_dict()
            )
            return
        if pretrained_model_name_or_path is None:
            return
        loading = {
            "cache_dir": cache_dir,
            "force_download": force_download,
            "proxies": proxies,
            "local_files_only": local_files_only,
            "token": token,
            "revision": revision,
            "subfolder": subfolder,
            **kwargs,
        }
        try:
            self.generation_config = self.generation_config_class.from_pretrained(
                pretrained_model_name_or_path,
                _from_auto=from_auto_class,
                _from_pipeline=from_pipeline,
                **loading,
            )
        except OSError:
            self.generation_config = self.generation_config_class.from_pretrained(
                pretrained_model_name_or_path,
                config_file_name="config.json",
                _from_auto=from_auto_class,
                _from_pipeline=from_pipeline,
                _from_model_config=True,
                **loading,
            )

    @torch.no_grad()
    def generate(
        self,
        input_ids=None,
        attention_mask=None,
        max_new_tokens=None,
        max_length=None,
        do_sample=None,
        temperature=None,
        top_k=None,
        top_p=None,
        eos_token_id=None,
        pad_token_id=None,
        bos_token_id=None,
        presence_penalty=None,
        frequency_penalty=None,
        repetition_penalty=None,
        dllm_length_penalty=None,
        dllm_length_penalty_start=None,
        dllm_length_penalty_window=None,
        dllm_think_end_bias=None,
        dllm_think_end_start=None,
        dllm_think_end_window=None,
        dllm_think_end_token_id=None,
        threshold=None,
        block_size=None,
        use_cache=None,
        return_dict_in_generate=None,
        output_scores=None,
        streamer=None,
        generation_config=None,
        num_beams=None,
        num_return_sequences=None,
        early_stopping=None,
        length_penalty=None,
        no_repeat_ngram_size=None,
        min_length=None,
        min_new_tokens=None,
        max_time=None,
        stopping_criteria=None,
        logits_processor=None,
        logits_warper=None,
        bad_words_ids=None,
        force_words_ids=None,
        suppress_tokens=None,
        forced_bos_token_id=None,
        forced_eos_token_id=None,
        assistant_model=None,
        prompt_lookup_num_tokens=None,
        cache_implementation=None,
        cache_config=None,
        synced_gpus=None,
        constraints=None,
        diversity_penalty=None,
        num_beam_groups=None,
        encoder_repetition_penalty=None,
        renorm_logits=None,
        *,
        inputs=None,
        disable_compile=None,
        compile_config=None,
    ):
        if inputs is not None:
            if input_ids is not None:
                raise TypeError("Specify only one of inputs and input_ids")
            input_ids = inputs
        if generation_config is None:
            source = self.generation_config
        elif isinstance(generation_config, CloverGenerationConfig):
            source = generation_config
        elif isinstance(generation_config, dict):
            source = self.generation_config_class.from_dict(generation_config)
        else:
            source = self.generation_config_class.from_dict(
                generation_config.to_dict()
            )

        if input_ids is None or not isinstance(input_ids, torch.Tensor):
            raise ValueError("input_ids must be a token tensor")
        if input_ids.ndim != 2 or input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be a nonempty [batch, time] matrix")
        if input_ids.dtype == torch.bool or input_ids.is_floating_point():
            raise ValueError("input_ids must contain integer token IDs")
        vocab_size = self.config.vocab
        if (input_ids < 0).any() or (input_ids >= vocab_size).any():
            raise ValueError("input_ids contains an out-of-vocabulary token ID")
        batch, _ = input_ids.shape
        device = input_ids.device

        if attention_mask is None:
            mask = torch.ones(batch, input_ids.shape[1], dtype=torch.bool, device=device)
        else:
            if not isinstance(attention_mask, torch.Tensor):
                raise ValueError("attention_mask must be a tensor")
            if attention_mask.ndim != 2 or attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask shape must match input_ids")
            if attention_mask.dtype != torch.bool:
                if attention_mask.is_floating_point() and not torch.isfinite(attention_mask).all():
                    raise ValueError("attention_mask must contain finite 0/1 values")
                if not ((attention_mask == 0) | (attention_mask == 1)).all():
                    raise ValueError("attention_mask must contain 0/1 values")
            mask = attention_mask.to(device=device, dtype=torch.bool)
        if not mask.any(dim=1).all():
            raise ValueError("prompts must contain at least one valid token")

        def effective(explicit, configured):
            return configured if explicit is None else explicit

        if effective(compile_config, source.compile_config) is not None:
            raise NotImplementedError("Clover does not support automatic compilation")
        if effective(disable_compile, source.disable_compile) not in (None, True):
            raise NotImplementedError("Clover does not support automatic compilation")
        if effective(num_beams, source.num_beams) not in (None, 1):
            raise NotImplementedError("Clover does not support beam search")
        if effective(num_return_sequences, source.num_return_sequences) not in (None, 1):
            raise NotImplementedError("Clover returns one sequence per prompt")
        if effective(early_stopping, source.early_stopping) not in (None, False, "never"):
            raise NotImplementedError("Clover does not support early-stopping modes")
        if effective(length_penalty, source.length_penalty) not in (None, 1.0):
            raise NotImplementedError("Clover does not support length_penalty")
        if effective(no_repeat_ngram_size, source.no_repeat_ngram_size) not in (None, 0):
            raise NotImplementedError("Clover does not support no_repeat_ngram_size")
        if effective(min_length, source.min_length) not in (None, 0):
            raise NotImplementedError("Clover does not support min_length")
        if effective(min_new_tokens, source.min_new_tokens) not in (None, 0):
            raise NotImplementedError("Clover does not support min_new_tokens")
        if effective(max_time, source.max_time) is not None:
            raise NotImplementedError("Clover does not support max_time")
        if source.stop_strings is not None:
            raise NotImplementedError("Clover does not support stop strings")
        if stopping_criteria is not None or logits_processor is not None or logits_warper is not None:
            raise NotImplementedError("Clover does not support custom processor callbacks")
        if effective(bad_words_ids, source.bad_words_ids) is not None or effective(force_words_ids, source.force_words_ids) is not None:
            raise NotImplementedError("Clover does not support constrained token lists")
        if (
            effective(suppress_tokens, source.suppress_tokens) is not None
            or source.begin_suppress_tokens is not None
            or effective(forced_bos_token_id, source.forced_bos_token_id) is not None
            or effective(forced_eos_token_id, source.forced_eos_token_id) is not None
        ):
            raise NotImplementedError("Clover does not support forced or suppressed tokens")
        if assistant_model is not None or effective(prompt_lookup_num_tokens, source.prompt_lookup_num_tokens) is not None:
            raise NotImplementedError("Clover does not support assisted generation")
        if effective(cache_implementation, source.cache_implementation) is not None or effective(cache_config, source.cache_config) is not None:
            raise NotImplementedError("Clover uses only its native cache")
        if synced_gpus is not None and synced_gpus:
            raise NotImplementedError("Clover does not support synced generation")
        if effective(constraints, source.constraints) is not None:
            raise NotImplementedError("Clover does not support constrained generation")
        if effective(diversity_penalty, source.diversity_penalty) not in (None, 0, 0.0):
            raise NotImplementedError("Clover does not support diversity_penalty")
        if effective(num_beam_groups, source.num_beam_groups) not in (None, 1):
            raise NotImplementedError("Clover does not support beam groups")
        if effective(encoder_repetition_penalty, source.encoder_repetition_penalty) not in (None, 1.0):
            raise NotImplementedError("Clover does not support encoder_repetition_penalty")
        if effective(renorm_logits, source.renormalize_logits) not in (None, False):
            raise NotImplementedError("Clover does not support renorm_logits")

        do_sample_value = effective(do_sample, source.do_sample)
        if not isinstance(do_sample_value, bool):
            raise ValueError("do_sample must be a boolean")
        temperature_value = effective(temperature, source.temperature)
        if temperature_value is None:
            temperature_value = 1.0
        temperature_value = _validate_number(
            temperature_value,
            "temperature",
            low=0.0,
            low_inclusive=False,
        )
        top_k_value = effective(top_k, source.top_k)
        if top_k_value is not None:
            top_k_value = _validate_int(top_k_value, "top_k", minimum=0)
        top_p_value = effective(top_p, source.top_p)
        if top_p_value is None:
            top_p_value = 1.0
        top_p_value = _validate_number(
            top_p_value,
            "top_p",
            low=0.0,
            high=1.0,
            low_inclusive=False,
        )

        if use_cache is None:
            use_cache_value = source.use_cache
        else:
            use_cache_value = use_cache
        if not isinstance(use_cache_value, bool):
            raise ValueError("use_cache must be a boolean")
        if not use_cache_value:
            raise NotImplementedError("Clover generation requires its cache")

        return_dict_value = effective(
            return_dict_in_generate, source.return_dict_in_generate
        )
        output_scores_value = effective(output_scores, source.output_scores)
        if return_dict_value is None:
            return_dict_value = False
        if output_scores_value is None:
            output_scores_value = False
        if not isinstance(return_dict_value, bool) or not isinstance(output_scores_value, bool):
            raise ValueError("return_dict_in_generate and output_scores must be booleans")
        if output_scores_value and do_sample_value:
            raise ValueError("Clover sampled generation does not return scores")
        if output_scores_value and batch > 1:
            raise ValueError("Clover batched generation does not return scores")
        if streamer is not None and batch > 1:
            raise ValueError("Clover streaming supports one prompt at a time")

        max_new_tokens_value = effective(max_new_tokens, source.max_new_tokens)
        if max_new_tokens_value is not None:
            max_new_tokens_value = _validate_int(
                max_new_tokens_value, "max_new_tokens", minimum=0
            )
        max_length_value = effective(max_length, source.max_length)
        if max_length_value is not None:
            max_length_value = _validate_int(max_length_value, "max_length", minimum=0)

        threshold_value = effective(threshold, source.threshold)
        if threshold_value is None:
            threshold_value = self.config.denoising_config["threshold"]
        threshold_value = _validate_number(
            threshold_value, "threshold", low=0.0, high=1.0
        )

        configured_block = self.config.block_size
        block_value = effective(block_size, source.block_size)
        if block_value is None:
            block_value = configured_block
        block_value = _validate_int(block_value, "block_size", minimum=1)
        if configured_block % block_value:
            raise ValueError("block_size must divide the configured block width")

        presence_value = _validate_number(
            effective(presence_penalty, source.presence_penalty),
            "presence_penalty",
            low=-2.0,
            high=2.0,
        )
        frequency_value = _validate_number(
            effective(frequency_penalty, source.frequency_penalty),
            "frequency_penalty",
            low=-2.0,
            high=2.0,
        )
        repetition_value = _validate_number(
            effective(repetition_penalty, source.repetition_penalty),
            "repetition_penalty",
            low=0.0,
            high=2.0,
            low_inclusive=False,
        )
        length_strength = _validate_number(
            effective(dllm_length_penalty, source.dllm_length_penalty),
            "dllm_length_penalty",
            low=0.0,
        )
        length_start = _validate_int(
            effective(
                dllm_length_penalty_start, source.dllm_length_penalty_start
            ),
            "dllm_length_penalty_start",
            minimum=0,
        )
        length_window = _validate_int(
            effective(
                dllm_length_penalty_window, source.dllm_length_penalty_window
            ),
            "dllm_length_penalty_window",
            minimum=1,
        )
        think_strength = _validate_number(
            effective(dllm_think_end_bias, source.dllm_think_end_bias),
            "dllm_think_end_bias",
            low=0.0,
        )
        think_start = _validate_int(
            effective(dllm_think_end_start, source.dllm_think_end_start),
            "dllm_think_end_start",
            minimum=0,
        )
        think_window = _validate_int(
            effective(dllm_think_end_window, source.dllm_think_end_window),
            "dllm_think_end_window",
            minimum=1,
        )
        think_id_value = effective(
            dllm_think_end_token_id, source.dllm_think_end_token_id
        )
        if think_id_value is not None:
            think_id_value = _validate_id(
                think_id_value, vocab_size, "dllm_think_end_token_id"
            )
        elif think_strength > 0.0:
            raise ValueError(
                "dllm_think_end_token_id is required for a positive thinking bias"
            )

        eos_value = effective(eos_token_id, source.eos_token_id)
        if eos_value is None:
            eos_value = self.config.eos_token_id
        stops = tuple(
            _validate_id(token, vocab_size, "eos_token_id")
            for token in _stop_ids(eos_value)
        )
        pad_value = effective(pad_token_id, source.pad_token_id)
        if pad_value is None:
            pad_value = self.config.pad_token_id
        if pad_value is None:
            pad_value = stops[0] if stops else 0
        pad_value = _validate_id(pad_value, vocab_size, "pad_token_id")
        stop_set = set(stops)
        mask_token_id = self.config.mask_token_id

        budgets: list[int] = []
        for row in range(batch):
            valid_length = int(mask[row].sum().item())
            if valid_length == 0:
                raise ValueError("prompts must contain at least one valid token")
            if max_new_tokens_value is not None:
                budget = max_new_tokens_value
            else:
                length_limit = 20 if max_length_value is None else max_length_value
                budget = max(0, length_limit - valid_length)
            block_count = (budget + block_value - 1) // block_value
            if (
                valid_length > self.config.max_position_embeddings
                or valid_length + block_count * block_value
                > self.config.max_position_embeddings
            ):
                raise ValueError("generation exceeds the configured context limit")
            budgets.append(budget)

        row_outputs: list[torch.Tensor] = []
        single_scores: list[torch.Tensor] = []
        for row in range(batch):
            prompt = input_ids[row]
            valid_prompt = prompt[mask[row]]
            budget = budgets[row]
            prompt_out = self.commit(
                input_ids=valid_prompt.unsqueeze(0),
                attention_mask=torch.ones(
                    1, valid_prompt.numel(), dtype=torch.bool, device=device
                ),
                use_cache=True,
            )
            cache = prompt_out.cache
            if streamer is not None:
                streamer.put(valid_prompt.unsqueeze(0).detach().cpu())

            emitted: list[int] = []
            row_scores: list[torch.Tensor] = []
            done = budget == 0
            block_count = (budget + block_value - 1) // block_value
            for _ in range(block_count):
                if done:
                    break
                block_ids = torch.full(
                    (1, block_value),
                    mask_token_id,
                    dtype=input_ids.dtype,
                    device=device,
                )
                block_mask = torch.ones(
                    1, block_value, dtype=torch.bool, device=device
                )
                resolved = torch.zeros(block_value, dtype=torch.bool, device=device)
                block_scores = [None] * block_value if output_scores_value else None
                for _ in range(block_value):
                    preview = self.preview(
                        input_ids=block_ids,
                        attention_mask=block_mask,
                        cache=cache,
                        use_cache=True,
                    )
                    logits = preview.logits[0].float()
                    block_tokens = [
                        int(token) for token in block_ids[0].tolist()
                    ]
                    chosen = torch.empty(
                        block_value, dtype=torch.long, device=device
                    )
                    confidence = torch.empty(
                        block_value, dtype=logits.dtype, device=device
                    )
                    score_sites: list[torch.Tensor] = []
                    for site in range(block_value):
                        penalized = _penalize_logits(
                            logits[site],
                            emitted,
                            presence=presence_value,
                            frequency=frequency_value,
                            repetition=repetition_value,
                            length_strength=length_strength,
                            length_start=length_start,
                            length_window=length_window,
                            think_strength=think_strength,
                            think_start=think_start,
                            think_window=think_window,
                            think_id=think_id_value,
                            stops=stops,
                            pad_token_id=pad_value,
                            response_position=len(emitted) + site + 1,
                            block_tokens=block_tokens,
                        )
                        selectable = penalized.clone()
                        selectable[mask_token_id] = float("-inf")
                        if do_sample_value:
                            scaled = selectable / temperature_value
                            if top_k_value is not None and top_k_value > 0:
                                ordered = torch.sort(
                                    scaled, descending=True, stable=True
                                ).values
                                cutoff = ordered[
                                    min(top_k_value - 1, vocab_size - 1)
                                ]
                                scaled = scaled.masked_fill(
                                    scaled < cutoff, float("-inf")
                                )
                            if top_p_value < 1.0:
                                ordered, order = torch.sort(
                                    scaled, descending=True, stable=True
                                )
                                probabilities = ordered.softmax(dim=-1)
                                preceding = (
                                    probabilities.cumsum(dim=-1)
                                    - probabilities
                                )
                                discard = preceding > top_p_value
                                discard[0] = False
                                discard_mask = torch.zeros_like(
                                    scaled, dtype=torch.bool
                                ).scatter_(0, order, discard)
                                scaled = scaled.masked_fill(
                                    discard_mask, float("-inf")
                                )
                            token = int(
                                torch.multinomial(
                                    scaled.softmax(dim=-1), 1
                                ).item()
                            )
                        else:
                            token = int(selectable.argmax().item())
                        chosen[site] = token
                        confidence[site] = torch.softmax(
                            penalized, dim=-1
                        )[token]
                        if output_scores_value:
                            score_sites.append(selectable)

                    pending = ~resolved
                    qualified = pending & (confidence > threshold_value)
                    if qualified.any():
                        to_resolve = qualified
                    else:
                        masked_confidence = torch.where(
                            pending,
                            confidence,
                            torch.full_like(
                                confidence, float("-inf")
                            ),
                        )
                        earliest = int(
                            masked_confidence.argmax().item()
                        )
                        to_resolve = torch.zeros_like(pending)
                        to_resolve[earliest] = True
                    newly_resolved = torch.nonzero(
                        to_resolve, as_tuple=False
                    ).flatten().tolist()
                    for site in newly_resolved:
                        resolved[site] = True
                        block_ids[0, site] = int(chosen[site])
                        if block_scores is not None:
                            block_scores[site] = score_sites[site]
                    if resolved.all():
                        break

                for site in range(block_value):
                    if len(emitted) >= budget:
                        break
                    token = int(block_ids[0, site])
                    emitted.append(token)
                    if block_scores is not None:
                        row_scores.append(block_scores[site])
                    if streamer is not None:
                        streamer.put(
                            torch.tensor([[token]], dtype=torch.long).cpu()
                        )
                    if token in stop_set:
                        done = True
                        break
                    if len(emitted) >= budget:
                        done = True
                        break
                if not done:
                    committed = self.commit(
                        input_ids=block_ids,
                        attention_mask=block_mask,
                        cache=cache,
                        use_cache=True,
                    )
                    cache = committed.cache

            generated = torch.tensor(
                emitted, dtype=input_ids.dtype, device=device
            )
            row_outputs.append(torch.cat((prompt, generated), dim=0))
            if output_scores_value:
                single_scores.extend(row_scores)

        if streamer is not None:
            streamer.end()

        max_length_out = max(output.numel() for output in row_outputs)
        sequences = torch.full(
            (batch, max_length_out),
            pad_value,
            dtype=input_ids.dtype,
            device=device,
        )
        for row, output in enumerate(row_outputs):
            sequences[row, : output.numel()] = output

        scores_tensor = None
        if output_scores_value:
            scores_tensor = (
                torch.stack(single_scores, dim=0)
                if single_scores
                else torch.empty(
                    (0, vocab_size), dtype=torch.float32, device=device
                )
            )
        if return_dict_value:
            return GenerateDecoderOnlyOutput(
                sequences=sequences,
                scores=scores_tensor,
            )
        return sequences
