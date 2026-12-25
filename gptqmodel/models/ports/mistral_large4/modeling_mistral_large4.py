# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent Mistral Large 4 text, vision and multimodal implementation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.nn import rotary_cos_sin
from gptqmodel_torch.pixtral_layers import PixtralMLP, PixtralVisionRotaryEmbedding

from ..native.auto import NativePreTrainedModel
from ..native.auto.checkpoint import canonical_checkpoint_load_config
from ..rotary import SPLIT_HALF, RotaryEmbedding
from ..runtime import (
    BaseModelOutputWithPooling,
    Cache,
    CacheLayerMixin,
    GenerationMixin,
    GradientCheckpointingLayer,
    ModelOutput,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    load_pretrained_model,
    merge_with_config_defaults,
    slice_logits_to_keep,
    use_experts_implementation,
)
from ..runtime import initialization as init
from .configuration_mistral_large4 import (
    MistralLarge4Config,
    MistralLarge4TextConfig,
    MistralLarge4VisionConfig,
)


def _rotate_adjacent_prefix(
    tensor: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    *,
    start: int = 0,
    width: int,
) -> torch.Tensor:
    """Rotate adjacent input pairs and return the rotated span in split-half layout."""

    if width == 0:
        return tensor
    end = start + width
    span = tensor[..., start:end]
    even = span[..., 0::2]
    odd = span[..., 1::2]
    rotated = torch.cat(
        (even * cos_half - odd * sin_half, odd * cos_half + even * sin_half),
        dim=-1,
    )
    if start == 0 and end == tensor.shape[-1]:
        return rotated
    parts = []
    if start:
        parts.append(tensor[..., :start])
    parts.append(rotated)
    if end < tensor.shape[-1]:
        parts.append(tensor[..., end:])
    return torch.cat(parts, dim=-1)


class MistralLarge4RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        values = hidden_states.float()
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(hidden_states.dtype)


class MistralLarge4SoftmaxScaling(nn.Module):
    def __init__(self, heads: int):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(heads))
        self.bias = nn.Parameter(torch.ones(heads))

    def multiplier(self, position_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.log1p(position_ids.float()).unsqueeze(1).unsqueeze(-1)
        return (
            self.scale.float().view(1, -1, 1, 1) * positions
            + self.bias.float().view(1, -1, 1, 1)
        )


class MistralLarge4RotaryEmbedding(RotaryEmbedding):
    """YaRN frequencies with a learned log-frequency scale."""

    layout = SPLIT_HALF

    def __init__(self, config: MistralLarge4TextConfig, device=None):
        nn.Module.__init__(self)
        self.config = config
        self.max_seq_len_cached = self.original_max_seq_len = config.max_position_embeddings
        self.rope_type = config.rope_parameters["rope_type"]
        self.alpha = nn.Parameter(torch.zeros(config.qk_rope_head_dim // 2))
        frequencies, self.attention_scaling = self.compute_frequencies(device)
        self.register_buffer("inv_freq", frequencies, persistent=False)
        self.register_buffer("original_inv_freq", frequencies.clone(), persistent=False)

    def compute_frequencies(self, device=None):
        params = self.config.rope_parameters
        width = self.config.qk_rope_head_dim
        theta = float(params["rope_theta"])
        factor = float(params["factor"])
        original = float(params["original_max_position_embeddings"])
        beta_fast = float(params["beta_fast"])
        beta_slow = float(params["beta_slow"])
        j = torch.arange(width // 2, dtype=torch.float32, device=device)
        base = theta ** (-2.0 * j / width)
        low = math.floor(
            width * math.log(original / (2.0 * math.pi * beta_fast)) / (2.0 * math.log(theta))
        )
        high = math.ceil(
            width * math.log(original / (2.0 * math.pi * beta_slow)) / (2.0 * math.log(theta))
        )
        if high > low:
            ramp = torch.clamp((j - low) / (high - low), 0.0, 1.0)
        else:
            ramp = torch.ones_like(j)
        mask = 1.0 - ramp
        frequencies = (base * mask + base / factor * (1.0 - mask)) * torch.exp(
            self.alpha.to(device=device, dtype=torch.float32)
        )
        return frequencies, float(params["attention_factor"])

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        frequencies, scaling = self.compute_frequencies(self.inv_freq.device)
        self.inv_freq.copy_(frequencies)
        return rotary_cos_sin(
            position_ids,
            frequencies,
            x.dtype,
            scaling,
            interleaved=False,
        )


class MistralLarge4MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str):
        super().__init__()
        self.gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.act_fn(self.gate(hidden_states))
        up = self.up(hidden_states)
        return self.down(gate * up)


class MistralLarge4Router(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__()
        self.top_k = config.experts_per_token
        self.experts = config.n_routed_experts
        self.hidden_size = config.hidden_size
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(self.experts, self.hidden_size))

    def forward(self, hidden_states: torch.Tensor):
        logits = F.linear(hidden_states.float(), self.weight.float())
        probabilities = logits.softmax(dim=-1)
        order = probabilities.argsort(dim=-1, descending=True, stable=True)[..., : self.top_k]
        selected = probabilities.gather(-1, order)
        weights = selected / (selected.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.routed_scaling_factor
        return logits, weights, order


@use_experts_implementation
class MistralLarge4Experts(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__()
        self.config = config
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def _apply_gate(self, gate_up_output: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up_output.chunk(2, dim=-1)
        return self.act_fn(gate) * up

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros_like(hidden_states)
        for expert_index in range(self.num_experts):
            selected = top_k_index == expert_index
            token_mask = selected.any(dim=-1)
            if not token_mask.any():
                continue
            rows = hidden_states[token_mask]
            gate_up = F.linear(rows, self.gate_up_proj[expert_index])
            gate, up = gate_up.chunk(2, dim=-1)
            activated = self.act_fn(gate) * up
            contribution = F.linear(activated, self.down_proj[expert_index])
            routing = (top_k_weights * selected).sum(dim=-1)[token_mask]
            contribution = contribution * routing.to(contribution.dtype).unsqueeze(-1)
            output[token_mask] = output[token_mask] + contribution.to(output.dtype)
        return output


class MistralLarge4SparseMoeBlock(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__()
        self.router = MistralLarge4Router(config)
        self.experts = MistralLarge4Experts(config)
        self.shared_experts = MistralLarge4MLP(
            config.hidden_size,
            config.n_shared_experts * config.moe_intermediate_size,
            config.hidden_act,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        _, weights, indices = self.router(flat)
        routed = self.experts(flat, indices, weights)
        shared = self.shared_experts(flat)
        return (shared + routed).reshape_as(hidden_states).to(hidden_states.dtype)


@dataclass
class MistralLarge4AttentionContext:
    valid: torch.Tensor
    segments: torch.Tensor
    history_length: int
    total_length: int
    query_length: int
    positions: torch.Tensor
    last_count: torch.Tensor | None
    output_attentions: bool

    @property
    def query_valid(self) -> torch.Tensor:
        return self.valid[:, self.history_length :]


def _segments_from_positions(
    positions: torch.Tensor, initial: torch.Tensor | None = None
) -> torch.Tensor:
    batch, length = positions.shape
    device = positions.device
    if length == 0:
        return torch.empty((batch, 0), dtype=torch.long, device=device)
    boundary = torch.zeros((batch, length), dtype=torch.bool, device=device)
    if initial is None:
        boundary[:, 0] = True
    else:
        boundary[:, 0] = (positions[:, 0] - initial) != 1
    if length > 1:
        boundary[:, 1:] = (positions[:, 1:] - positions[:, :-1]) != 1
    return torch.cumsum(boundary.long(), dim=1) - 1


def _prepare_context(
    attention_mask,
    position_ids,
    cache,
    batch: int,
    length: int,
    device: torch.device,
    cu_seq_lens_q,
    output_attentions: bool,
) -> MistralLarge4AttentionContext:
    history_length = cache.get_seq_length() if cache is not None else 0
    total_length = history_length + length
    has_history = history_length > 0

    if has_history:
        if (
            cache._valid is not None
            and cache._valid.shape[-1] == history_length
            and cache._segments is not None
            and cache._positions is not None
        ):
            history_valid = cache._valid.to(device)
            history_segments = cache._segments.to(device)
            history_positions = cache._positions.to(device)
            history_last_count = (
                cache._last_count.to(device) if cache._last_count is not None else None
            )
        else:
            history_valid = torch.ones(
                (batch, history_length), dtype=torch.bool, device=device
            )
            history_positions = torch.arange(
                history_length, dtype=torch.long, device=device
            ).unsqueeze(0).expand(batch, -1)
            history_segments = _segments_from_positions(history_positions)
            history_last_count = None
    else:
        history_valid = None
        history_segments = None
        history_positions = None
        history_last_count = None

    if position_ids is None:
        positions = torch.arange(
            history_length, total_length, dtype=torch.long, device=device
        ).unsqueeze(0).expand(batch, -1)
    else:
        positions = torch.as_tensor(position_ids, device=device, dtype=torch.long)
        if positions.ndim == 1:
            positions = positions.unsqueeze(0)
        if positions.ndim != 2:
            raise ValueError("position_ids must be one or two dimensional")
        if positions.shape[0] == 1 and batch > 1:
            positions = positions.expand(batch, -1)
        if positions.shape[0] != batch:
            raise ValueError("position_ids batch does not match input batch")
        if positions.shape[1] == total_length and has_history:
            positions = positions[:, -length:]
        elif positions.shape[1] != length:
            raise ValueError(
                "position_ids must cover the current input or the full cached length"
            )

    mask = None
    full_mask = None
    if attention_mask is not None:
        mask = torch.as_tensor(attention_mask, device=device)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.ndim != 2:
            raise ValueError("attention_mask must be one or two dimensional")
        if mask.shape[0] == 1 and batch > 1:
            mask = mask.expand(batch, -1)
        if mask.shape[0] != batch:
            raise ValueError("attention_mask batch does not match input batch")
        if mask.shape[1] == total_length:
            full_mask = mask
        elif mask.shape[1] != length:
            raise ValueError(
                "attention_mask must cover the current input or the full cached length"
            )

    is_bool = mask is not None and mask.dtype == torch.bool
    cumulative = False
    if mask is not None and not is_bool and mask.numel() > 0:
        cumulative = float(mask.max().item()) > 1.0

    full_positions = (
        torch.cat((history_positions, positions), dim=1)
        if has_history
        else positions
    )

    last_count = None

    if cu_seq_lens_q is not None:
        if has_history:
            raise ValueError("Packed sequence boundaries require an empty cache")
        offsets = torch.as_tensor(cu_seq_lens_q, device=device, dtype=torch.long)
        if offsets.ndim == 1:
            if offsets.numel() < 2:
                raise ValueError("cu_seq_lens_q must contain at least two offsets")
            if int(offsets[0].item()) != 0 or int(offsets[-1].item()) != length:
                raise ValueError("cu_seq_lens_q must start at 0 and end at the input length")
            offsets = offsets.unsqueeze(0).expand(batch, -1)
        elif offsets.ndim == 2:
            if offsets.shape[0] == 1 and batch > 1:
                offsets = offsets.expand(batch, -1)
            if offsets.shape[0] != batch:
                raise ValueError("cu_seq_lens_q batch does not match input batch")
        else:
            raise ValueError("cu_seq_lens_q must be one or two dimensional")
        if offsets.shape[1] < 2:
            raise ValueError("cu_seq_lens_q must contain at least two offsets")
        packed_segments = torch.zeros(
            (batch, length), dtype=torch.long, device=device
        )
        for row in range(batch):
            row_offsets = offsets[row].tolist()
            if row_offsets[0] != 0 or row_offsets[-1] != length:
                raise ValueError(
                    "cu_seq_lens_q must start at 0 and end at the input length"
                )
            previous = 0
            for segment_index, end in enumerate(row_offsets[1:]):
                if end < previous or end > length:
                    raise ValueError("cu_seq_lens_q offsets must be nondecreasing")
                if end > previous:
                    packed_segments[row, previous:end] = segment_index
                previous = end
        boundary = torch.zeros((batch, length), dtype=torch.bool, device=device)
        boundary[:, 0] = True
        if length > 1:
            boundary[:, 1:] = (
                packed_segments[:, 1:] != packed_segments[:, :-1]
            ) | ((positions[:, 1:] - positions[:, :-1]) != 1)
        if mask is not None:
            if cumulative:
                counts = full_mask.long() if full_mask is not None else mask.long()
                increments = torch.diff(
                    torch.cat(
                        (
                            torch.zeros(
                                (batch, 1), dtype=torch.long, device=device
                            ),
                            counts,
                        ),
                        dim=1,
                    ),
                    dim=1,
                )
                valid = increments > 0
                if length > 1:
                    boundary[:, 1:] |= increments[:, 1:] > 1
                last_count = counts[:, -1]
            else:
                valid = (
                    full_mask.bool()
                    if full_mask is not None
                    else mask.bool()
                )
        else:
            valid = torch.ones((batch, length), dtype=torch.bool, device=device)
        segments = torch.cumsum(boundary.long(), dim=1) - 1
        return MistralLarge4AttentionContext(
            valid=valid,
            segments=segments,
            history_length=0,
            total_length=length,
            query_length=length,
            positions=positions,
            last_count=last_count,
            output_attentions=output_attentions,
        )

    if cumulative:
        if full_mask is not None:
            counts = full_mask.long()
            increments = torch.diff(
                torch.cat(
                    (
                        torch.zeros((batch, 1), dtype=torch.long, device=device),
                        counts,
                    ),
                    dim=1,
                ),
                dim=1,
            )
            valid = increments > 0
            boundary = increments > 1
            boundary[:, 0] = True
            if total_length > 1:
                boundary[:, 1:] |= (
                    full_positions[:, 1:] - full_positions[:, :-1]
                ) != 1
            segments = torch.cumsum(boundary.long(), dim=1) - 1
            last_count = counts[:, -1]
        else:
            counts_new = mask.long()
            if not has_history:
                increments = torch.diff(
                    torch.cat(
                        (
                            torch.zeros(
                                (batch, 1), dtype=torch.long, device=device
                            ),
                            counts_new,
                        ),
                        dim=1,
                    ),
                    dim=1,
                )
                valid = increments > 0
                boundary = increments > 1
                boundary[:, 0] = True
                if length > 1:
                    boundary[:, 1:] |= (
                        positions[:, 1:] - positions[:, :-1]
                    ) != 1
                segments = torch.cumsum(boundary.long(), dim=1) - 1
                last_count = counts_new[:, -1]
            else:
                if history_last_count is not None:
                    previous_count = history_last_count.unsqueeze(1)
                else:
                    previous_count = torch.zeros(
                        (batch, 1), dtype=torch.long, device=device
                    )
                increments = torch.diff(
                    torch.cat((previous_count, counts_new), dim=1), dim=1
                )
                new_valid = increments > 0
                boundary = increments > 1
                if length > 0:
                    boundary[:, 0] |= (
                        positions[:, 0] - history_positions[:, -1]
                    ) != 1
                if length > 1:
                    boundary[:, 1:] |= (
                        positions[:, 1:] - positions[:, :-1]
                    ) != 1
                new_segments = (
                    history_segments[:, -1:]
                    + torch.cumsum(boundary.long(), dim=1)
                )
                valid = torch.cat((history_valid, new_valid), dim=1)
                segments = torch.cat((history_segments, new_segments), dim=1)
                last_count = counts_new[:, -1]
    else:
        if full_mask is not None:
            full_valid = full_mask.bool()
            new_valid = full_valid[:, -length:]
        else:
            new_valid = (
                mask.bool()
                if mask is not None
                else torch.ones((batch, length), dtype=torch.bool, device=device)
            )
            full_valid = (
                torch.cat((history_valid, new_valid), dim=1)
                if has_history
                else new_valid
            )
        valid = full_valid
        if has_history:
            new_boundary = torch.zeros(
                (batch, length), dtype=torch.bool, device=device
            )
            if length > 0:
                new_boundary[:, 0] = (
                    positions[:, 0] - history_positions[:, -1]
                ) != 1
            if length > 1:
                new_boundary[:, 1:] = (
                    positions[:, 1:] - positions[:, :-1]
                ) != 1
            new_segments = (
                history_segments[:, -1:]
                + torch.cumsum(new_boundary.long(), dim=1)
            )
            segments = torch.cat((history_segments, new_segments), dim=1)
        else:
            segments = _segments_from_positions(positions)

    return MistralLarge4AttentionContext(
        valid=valid,
        segments=segments,
        history_length=history_length,
        total_length=total_length,
        query_length=length,
        positions=full_positions,
        last_count=last_count,
        output_attentions=output_attentions,
    )


def _query_validity(
    attention_mask,
    batch: int,
    length: int,
    device: torch.device,
    cache,
) -> torch.Tensor:
    if attention_mask is None:
        return torch.ones((batch, length), dtype=torch.bool, device=device)
    mask = torch.as_tensor(attention_mask, device=device)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)
    if mask.ndim != 2:
        raise ValueError("attention_mask must be one or two dimensional")
    if mask.shape[0] == 1 and batch > 1:
        mask = mask.expand(batch, -1)
    if mask.shape[0] != batch:
        raise ValueError("attention_mask batch does not match input batch")
    history_length = cache.get_seq_length() if cache is not None else 0
    total_length = history_length + length
    if mask.shape[1] == total_length:
        full = mask
        new = mask[:, -length:]
    elif mask.shape[1] == length:
        full = None
        new = mask
    else:
        raise ValueError(
            "attention_mask must cover the current input or the full cached length"
        )
    if mask.dtype == torch.bool:
        return new.bool()
    if mask.numel() == 0 or float(mask.max().item()) <= 1.0:
        return new != 0
    counts_new = new.long()
    if full is not None:
        counts = full.long()
        increments = torch.diff(
            torch.cat(
                (
                    torch.zeros((batch, 1), dtype=torch.long),
                    counts,
                ),
                dim=1,
            ),
            dim=1,
        )
        return increments[:, -length:] > 0
    if history_length > 0 and cache is not None and cache._last_count is not None:
        previous_count = cache._last_count.to(device).unsqueeze(1)
        increments = torch.diff(
            torch.cat((previous_count, counts_new), dim=1), dim=1
        )
        return increments > 0
    increments = torch.diff(
        torch.cat(
            (
                torch.zeros((batch, 1), dtype=counts_new.dtype),
                counts_new,
            ),
            dim=1,
        ),
        dim=1,
    )
    return increments > 0


def _slice_query_valid(query_valid: torch.Tensor, logits_to_keep) -> torch.Tensor:
    if isinstance(logits_to_keep, torch.Tensor) and logits_to_keep.ndim == 2:
        if logits_to_keep.dtype == torch.bool:
            return query_valid[logits_to_keep]
        return torch.take_along_dim(query_valid, logits_to_keep, dim=1)
    if isinstance(logits_to_keep, int):
        if logits_to_keep == 0:
            return query_valid
        return query_valid[:, -logits_to_keep:]
    return query_valid[:, logits_to_keep]


class MistralLarge4Indexer(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__()
        self.config = config
        self.q_input_norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.q = nn.Linear(
            config.hidden_size,
            config.index_n_heads * config.index_head_dim,
            bias=False,
        )
        self.k = nn.Linear(
            config.hidden_size, config.index_head_dim, bias=False
        )
        self.k_norm = nn.LayerNorm(config.index_head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(
            config.hidden_size, config.index_n_heads, bias=False
        )
        self.softmax_scaling = MistralLarge4SoftmaxScaling(
            config.index_n_heads
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
        rotary: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = hidden_states.shape
        heads = self.config.index_n_heads
        width = self.config.index_head_dim
        rope_width = self.config.qk_rope_head_dim
        normalized = self.q_input_norm(hidden_states)
        q = (
            self.q(normalized)
            .view(batch, length, heads, width)
            .transpose(1, 2)
        )
        k = self.k_norm(self.k(hidden_states))
        weights = self.weights_proj(hidden_states)
        if rotary:
            q = _rotate_adjacent_prefix(
                q,
                cos_half.unsqueeze(1),
                sin_half.unsqueeze(1),
                start=0,
                width=rope_width,
            )
            k = _rotate_adjacent_prefix(
                k, cos_half, sin_half, start=0, width=rope_width
            )
        q = q * self.softmax_scaling.multiplier(position_ids).to(q.dtype)
        return q, k, weights


class MistralLarge4CacheLayer(CacheLayerMixin):
    """Per-layer KV or indexer state for Mistral Large 4."""

    is_croppable = True
    is_compileable = False
    is_sliding = False

    def __init__(
        self,
        owner: bool,
        full_indexer: bool,
        latent_width: int,
        rope_width: int,
        index_width: int,
    ):
        super().__init__()
        self.owner = owner
        self.full_indexer = full_indexer
        self.latent_width = latent_width
        self.rope_width = rope_width
        self.index_width = index_width
        self.index_keys: torch.Tensor | None = None

    @property
    def indexer(self) -> torch.Tensor | None:
        return self.index_keys

    def lazy_initialization(
        self, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> None:
        self.device = key_states.device
        self.keys = key_states
        self.values = value_states
        self.is_initialized = True

    def update_kv(
        self, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        else:
            self.keys = torch.cat((self.keys, key_states), dim=2)
            self.values = torch.cat((self.values, value_states), dim=2)
        return self.keys, self.values

    def update_index(self, key_states: torch.Tensor) -> torch.Tensor:
        if self.index_keys is None:
            self.index_keys = key_states
        else:
            self.index_keys = torch.cat((self.index_keys, key_states), dim=1)
        return self.index_keys

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.update_kv(key_states, value_states)

    def get_seq_length(self) -> int:
        if not self.is_initialized or self.keys is None:
            return 0
        return self.keys.shape[2]

    def get_max_length(self) -> int:
        return -1

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    def reset(self) -> None:
        self.keys = None
        self.values = None
        self.index_keys = None
        self.is_initialized = False

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError(
                "MistralLarge4CacheLayer.crop expects a non-positive count"
            )
        if tokens_to_remove == 0:
            return
        remove = -tokens_to_remove
        lengths = []
        if self.keys is not None:
            lengths.append(self.keys.shape[2])
        if self.index_keys is not None:
            lengths.append(self.index_keys.shape[1])
        if not lengths:
            return
        length = max(lengths)
        if remove > length:
            raise ValueError("MistralLarge4 cache cannot crop beyond its length")
        keep = length - remove
        if keep == 0:
            self.reset()
            return
        if self.keys is not None:
            self.keys = self.keys[:, :, :keep, :]
        if self.values is not None:
            self.values = self.values[:, :, :keep, :]
        if self.index_keys is not None:
            self.index_keys = self.index_keys[:, :keep, :]

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        if self.keys is not None:
            self.keys = self.keys.index_select(0, beam_idx.to(self.keys.device))
        if self.values is not None:
            self.values = self.values.index_select(
                0, beam_idx.to(self.values.device)
            )
        if self.index_keys is not None:
            self.index_keys = self.index_keys.index_select(
                0, beam_idx.to(self.index_keys.device)
            )

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self.keys is not None:
            self.keys = self.keys.repeat_interleave(repeats, dim=0)
        if self.values is not None:
            self.values = self.values.repeat_interleave(repeats, dim=0)
        if self.index_keys is not None:
            self.index_keys = self.index_keys.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.keys is not None:
            self.keys = self.keys.index_select(0, indices)
        if self.values is not None:
            self.values = self.values.index_select(0, indices)
        if self.index_keys is not None:
            self.index_keys = self.index_keys.index_select(0, indices)


class MistralLarge4Cache(Cache):
    """Cache for shared KV owners, readers and full-indexer selections."""

    def __init__(self, config):
        if isinstance(config, MistralLarge4Config):
            text_config = config.text_config
        else:
            text_config = config
        self.config = text_config
        layers = []
        for index in range(text_config.layers_hidden):
            owner = text_config.kv_source_layers[index] == index
            full = text_config.indexer_types[index] == "full"
            rope_width = (
                text_config.qk_rope_head_dim
                if text_config.no_rope_layers[index] == 1
                else 0
            )
            layers.append(
                MistralLarge4CacheLayer(
                    owner=owner,
                    full_indexer=full,
                    latent_width=text_config.kv_lora_rank,
                    rope_width=rope_width,
                    index_width=text_config.index_head_dim,
                )
            )
        super().__init__(layers=layers)
        self._valid: torch.Tensor | None = None
        self._segments: torch.Tensor | None = None
        self._positions: torch.Tensor | None = None
        self._last_count: torch.Tensor | None = None

    def get_seq_length(self, layer_idx: int = 0) -> int:
        for layer in self.layers:
            if layer.owner:
                return layer.get_seq_length()
        return 0

    def get_mask_sizes(
        self, query_length: int, layer_idx: int
    ) -> tuple[int, int]:
        return self.get_seq_length(layer_idx) + query_length, 0

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()
        self._valid = None
        self._segments = None
        self._positions = None
        self._last_count = None

    def crop(self, tokens_to_remove: int) -> None:
        for layer in self.layers:
            layer.crop(tokens_to_remove)
        if tokens_to_remove == 0:
            return
        if self._valid is None or self._segments is None or self._positions is None:
            return
        remove = -tokens_to_remove
        if tokens_to_remove > 0:
            raise ValueError("MistralLarge4Cache.crop expects a non-positive count")
        length = self._valid.shape[1]
        if remove > length:
            raise ValueError("MistralLarge4Cache cannot crop beyond its length")
        keep = length - remove
        if keep == 0:
            self._valid = None
            self._segments = None
            self._positions = None
            self._last_count = None
        else:
            self._valid = self._valid[:, :keep]
            self._segments = self._segments[:, :keep]
            self._positions = self._positions[:, :keep]
            if self._last_count is not None:
                self._last_count = self._last_count.clone()

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        for layer in self.layers:
            layer.reorder_cache(beam_idx)
        if self._valid is not None:
            self._valid = self._valid.index_select(0, beam_idx.to(self._valid.device))
            self._segments = self._segments.index_select(
                0, beam_idx.to(self._segments.device)
            )
            self._positions = self._positions.index_select(
                0, beam_idx.to(self._positions.device)
            )
            if self._last_count is not None:
                self._last_count = self._last_count.index_select(
                    0, beam_idx.to(self._last_count.device)
                )

    def batch_repeat_interleave(self, repeats: int) -> None:
        for layer in self.layers:
            layer.batch_repeat_interleave(repeats)
        if self._valid is not None:
            self._valid = self._valid.repeat_interleave(repeats, dim=0)
            self._segments = self._segments.repeat_interleave(repeats, dim=0)
            self._positions = self._positions.repeat_interleave(repeats, dim=0)
            if self._last_count is not None:
                self._last_count = self._last_count.repeat_interleave(
                    repeats, dim=0
                )

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        for layer in self.layers:
            layer.batch_select_indices(indices)
        if self._valid is not None:
            self._valid = self._valid.index_select(0, indices)
            self._segments = self._segments.index_select(0, indices)
            self._positions = self._positions.index_select(0, indices)
            if self._last_count is not None:
                self._last_count = self._last_count.index_select(0, indices)


class MistralLarge4Attention(nn.Module):
    def __init__(self, config: MistralLarge4TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.heads = config.attention_heads
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.index_n_heads = config.index_n_heads
        self.index_head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.rotary = config.no_rope_layers[layer_idx] == 1
        self.source_layer = config.kv_source_layers[layer_idx]
        self.is_owner = self.source_layer == layer_idx
        self.full_indexer = config.indexer_types[layer_idx] == "full"
        self.q = nn.Linear(
            config.hidden_size, self.heads * self.qk_head_dim, bias=False
        )
        self.out = nn.Linear(
            self.heads * self.v_head_dim, config.hidden_size, bias=False
        )
        if self.is_owner:
            self.kv_a_proj_with_mqa = nn.Linear(
                config.hidden_size,
                self.kv_lora_rank
                + (self.qk_rope_head_dim if self.rotary else 0),
                bias=False,
            )
            self.kv_a_layernorm = MistralLarge4RMSNorm(
                self.kv_lora_rank, config.rms_norm_eps
            )
        key_content_width = self.qk_head_dim - (
            self.qk_rope_head_dim if self.rotary else 0
        )
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.heads * (key_content_width + self.v_head_dim),
            bias=False,
        )
        self.softmax_scaling = MistralLarge4SoftmaxScaling(self.heads)
        if self.full_indexer:
            self.indexer = MistralLarge4Indexer(config)

    def _select_indexer_keys(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        context: MistralLarge4AttentionContext,
    ) -> torch.Tensor:
        batch, length, total_length = (
            q.shape[0],
            q.shape[2],
            k.shape[1],
        )
        width = self.index_head_dim
        heads = self.index_n_heads
        q32 = q.float()
        k32 = k.float()
        w32 = weights.float().permute(0, 2, 1).unsqueeze(-1)
        dots = torch.einsum("bjtd,bkd->bjtk", q32, k32) * (
            width ** -0.5
        )
        scores = (dots.relu() * w32).sum(dim=1) / (heads ** 0.5)
        key_valid = context.valid[:, None, :]
        query_valid = context.query_valid[:, :, None]
        key_positions = torch.arange(
            total_length, device=scores.device
        ).unsqueeze(0).unsqueeze(1)
        query_positions = (
            torch.arange(length, device=scores.device).unsqueeze(0)
            + context.history_length
        ).unsqueeze(-1)
        causal = key_positions <= query_positions
        same_segment = (
            context.segments[:, context.history_length :][:, :, None]
            == context.segments[:, None, :]
        )
        eligible = query_valid & key_valid & causal & same_segment
        scores = scores.masked_fill(~eligible, float("-inf"))
        order = torch.argsort(scores, dim=-1, descending=True, stable=True)
        keep = min(self.index_topk, total_length)
        selected = order[..., :keep]
        if keep < self.index_topk:
            padding = torch.full(
                (batch, length, self.index_topk - keep),
                -1,
                dtype=order.dtype,
                device=order.device,
            )
            selected = torch.cat((selected, padding), dim=-1)
        gathered = scores.gather(-1, selected.clamp_min(0))
        return selected.masked_fill(torch.isneginf(gathered), -1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
        context: MistralLarge4AttentionContext,
        cache: MistralLarge4Cache | None,
        kv_state: dict,
        index_state: dict,
    ):
        batch, length, _ = hidden_states.shape
        q = (
            self.q(hidden_states)
            .view(batch, length, self.heads, self.qk_head_dim)
            .transpose(1, 2)
        )
        if self.rotary:
            q = _rotate_adjacent_prefix(
                q,
                cos_half.unsqueeze(1),
                sin_half.unsqueeze(1),
                start=self.qk_nope_head_dim,
                width=self.qk_rope_head_dim,
            )
        q = q * self.softmax_scaling.multiplier(position_ids).to(q.dtype)

        if self.is_owner:
            projected = self.kv_a_proj_with_mqa(hidden_states)
            latent = projected[..., : self.kv_lora_rank]
            new_keys = self.kv_a_layernorm(latent).unsqueeze(1)
            if self.rotary:
                positional = projected[..., self.kv_lora_rank :]
                positional = _rotate_adjacent_prefix(
                    positional,
                    cos_half,
                    sin_half,
                    start=0,
                    width=self.qk_rope_head_dim,
                )
                new_values = positional.unsqueeze(1)
            else:
                new_values = hidden_states.new_zeros((batch, 1, length, 0))
            if cache is not None:
                keys, values = cache.layers[self.layer_idx].update_kv(
                    new_keys, new_values
                )
            else:
                keys, values = new_keys, new_values
            kv_state[self.layer_idx] = (keys, values)
        else:
            if self.source_layer not in kv_state:
                raise ValueError(
                    "KV source layer must be evaluated before its reader"
                )
            keys, values = kv_state[self.source_layer]

        key_content_width = self.qk_head_dim - (
            self.qk_rope_head_dim if self.rotary else 0
        )
        expanded = self.kv_b_proj(keys.squeeze(1))
        expanded = expanded.view(
            batch,
            keys.shape[2],
            self.heads,
            key_content_width + self.v_head_dim,
        ).permute(0, 2, 1, 3)
        key_content = expanded[..., :key_content_width]
        values_heads = expanded[..., key_content_width:]
        if self.rotary:
            positional_keys = (
                values.squeeze(1)
                .unsqueeze(1)
                .expand(-1, self.heads, -1, -1)
            )
            key = torch.cat((key_content, positional_keys), dim=-1)
        else:
            key = key_content

        if self.full_indexer:
            index_q, index_k, index_weights = self.indexer(
                hidden_states,
                position_ids,
                cos_half,
                sin_half,
                self.rotary,
            )
            if cache is not None:
                index_keys = cache.layers[
                    self.layer_idx
                ].update_index(index_k)
            else:
                index_keys = index_k
            selected = self._select_indexer_keys(
                index_q, index_keys, index_weights, context
            )
            index_state["last_selection"] = selected
        else:
            selected = index_state["last_selection"]

        total_length = key.shape[2]
        scores = torch.einsum(
            "batd,bakd->batk", q, key
        ) * (self.qk_head_dim ** -0.5)
        valid_slots = selected >= 0
        selected_safe = selected.clamp_min(0)
        selected_heads = selected_safe.unsqueeze(1).expand(
            -1, self.heads, -1, -1
        )
        gathered_scores = scores.gather(-1, selected_heads)
        valid_slots_heads = valid_slots.unsqueeze(1).expand(
            -1, self.heads, -1, -1
        )
        gathered_scores = gathered_scores.masked_fill(
            ~valid_slots_heads, float("-inf")
        )
        active = (valid_slots.any(dim=-1) & context.query_valid).unsqueeze(
            1
        ).unsqueeze(-1)
        gathered_scores = gathered_scores.masked_fill(~active, 0.0)
        attention_weights = torch.softmax(gathered_scores, dim=-1)
        attention_weights = attention_weights.masked_fill(~active, 0.0)

        gathered_values = values_heads.unsqueeze(3).expand(
            -1, -1, -1, selected.shape[-1], -1
        ).gather(
            2,
            selected_safe.unsqueeze(1)
            .unsqueeze(-1)
            .expand(-1, self.heads, -1, -1, self.v_head_dim),
        )
        gathered_values = gathered_values.masked_fill(
            ~valid_slots.unsqueeze(1).unsqueeze(-1), 0.0
        )
        output = (
            attention_weights.unsqueeze(-1) * gathered_values
        ).sum(dim=-2)
        output = output.transpose(1, 2).reshape(
            batch, length, self.heads * self.v_head_dim
        )
        output = self.out(output)

        weights = None
        if context.output_attentions:
            weights = torch.zeros(
                (batch, self.heads, length, total_length),
                dtype=attention_weights.dtype,
                device=attention_weights.device,
            )
            indices = selected_safe.unsqueeze(1).expand(
                -1, self.heads, -1, -1
            )
            weights.scatter_add_(3, indices, attention_weights)
        return output, weights


class MistralLarge4DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: MistralLarge4TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = MistralLarge4RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.post_attention_layernorm = MistralLarge4RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.self_attn = MistralLarge4Attention(config, layer_idx)
        if config.mlp_layer_types[layer_idx] == "dense":
            self.mlp = MistralLarge4MLP(
                config.hidden_size,
                config.intermediate_size,
                config.hidden_act,
            )
        else:
            self.mlp = MistralLarge4SparseMoeBlock(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        segments: torch.Tensor | None = None,
        history_length: int = 0,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache: MistralLarge4Cache | None = None,
        kv_state: dict | None = None,
        index_state: dict | None = None,
        output_attentions: bool = False,
        **kwargs,
    ):
        del kwargs
        if position_embeddings is None:
            raise ValueError("Mistral Large 4 decoder layers require position_embeddings")
        cos_half, sin_half = position_embeddings
        batch, length, _ = hidden_states.shape
        device = hidden_states.device
        if position_ids is None:
            position_ids = (
                torch.arange(
                    history_length,
                    history_length + length,
                    dtype=torch.long,
                    device=device,
                )
                .unsqueeze(0)
                .expand(batch, -1)
            )
        total_length = history_length + length
        if attention_mask is None:
            valid = torch.ones((batch, total_length), dtype=torch.bool, device=device)
        else:
            valid = torch.as_tensor(attention_mask, device=device)
            valid = valid if valid.dtype == torch.bool else valid != 0
        if segments is None:
            segments = _segments_from_positions(position_ids)
            if history_length:
                history_segments = torch.zeros(
                    (batch, history_length), dtype=segments.dtype, device=device
                )
                segments = torch.cat(
                    (history_segments, segments + 1), dim=1
                )
        context = MistralLarge4AttentionContext(
            valid=valid,
            segments=segments,
            history_length=history_length,
            total_length=total_length,
            query_length=length,
            positions=position_ids,
            last_count=None,
            output_attentions=bool(output_attentions),
        )
        if kv_state is None:
            kv_state = {}
        if index_state is None:
            index_state = {}
        residual = hidden_states
        normalized = self.input_layernorm(hidden_states)
        attention_output, _ = self.self_attn(
            normalized,
            position_ids,
            cos_half,
            sin_half,
            context,
            cache,
            kv_state,
            index_state,
        )
        hidden_states = residual + attention_output
        residual = hidden_states
        normalized = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(normalized)
        return hidden_states, kv_state, index_state


class MistralLarge4PreTrainedModel(NativePreTrainedModel):
    config_class = MistralLarge4Config
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _can_compile_fullgraph = False
    _tied_weights_keys = {}
    _no_split_modules = []
    _can_record_outputs = {}

    @classmethod
    def _can_set_experts_implementation(cls):
        return False

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=None, *model_args, config=None, **kwargs):
        if cls.config_class is MistralLarge4Config and pretrained_model_name_or_path is not None:
            from .checkpoint import (
                create_checkpoint_shadow,
                remove_checkpoint_shadow,
                resolve_consolidated_index,
            )

            index_path, config_dir = resolve_consolidated_index(
                pretrained_model_name_or_path,
                subfolder=kwargs.get("subfolder"),
            )
            if index_path is not None:
                shadow = create_checkpoint_shadow(config_dir)
                shadow_kwargs = dict(kwargs)
                shadow_kwargs.pop("subfolder", None)
                try:
                    if config is None:
                        config = cls.config_class.from_pretrained(config_dir)
                    model = super().from_pretrained(
                        shadow, *model_args, config=config, **shadow_kwargs
                    )
                finally:
                    remove_checkpoint_shadow(shadow)
                model.config.__dict__.pop("quantization_config", None)
                model.config.name_or_path = str(pretrained_model_name_or_path)
                return model
        return super().from_pretrained(
            pretrained_model_name_or_path, *model_args, config=config, **kwargs
        )

    def save_pretrained(self, *args, **kwargs):
        state_dict = kwargs.pop("state_dict", None)
        save_original_format = kwargs.pop("save_original_format", True)
        if state_dict is None and save_original_format:
            from .checkpoint import to_external_state_dict

            state_dict = to_external_state_dict(self.state_dict())
            save_original_format = False
        return super().save_pretrained(
            *args,
            state_dict=state_dict,
            save_original_format=save_original_format,
            **kwargs,
        )

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, MistralLarge4RotaryEmbedding):
            init.zeros_(module.alpha)
            module.reset_frequencies()
            return
        if isinstance(module, PixtralVisionRotaryEmbedding):
            frequencies = module.frequencies()
            init.copy_(module.inv_freq, frequencies)
            init.copy_(module.original_inv_freq, frequencies)
            return
        if isinstance(module, MistralLarge4SoftmaxScaling):
            init.zeros_(module.scale)
            init.ones_(module.bias)
            return
        if isinstance(self.config, MistralLarge4Config):
            std = self.config.text_config.initializer_range
        else:
            std = self.config.initializer_range
        if isinstance(module, MistralLarge4Router):
            init.normal_(module.weight, std=std)
            return
        if isinstance(module, MistralLarge4Experts):
            init.normal_(module.gate_up_proj, std=std)
            init.normal_(module.down_proj, std=std)
            return
        super()._init_weights(module)

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return {
            name: value
            for name, value in state_dict.items()
            if not name.startswith("mtp_dspark.")
        }

    @staticmethod
    def _load_pretrained_model(
        model,
        state_dict,
        checkpoint_files,
        load_config,
        expected_keys=None,
    ):
        from .checkpoint import (
            checkpoint_index_has_fp8,
            checkpoint_mapping,
            checkpoint_state_has_fp8,
            decode_checkpoint_state_dict,
            read_checkpoint_tensors,
        )

        target_dtype = (
            load_config.dtype
            if isinstance(load_config.dtype, torch.dtype)
            else torch.float32
        )
        if state_dict is not None and checkpoint_state_has_fp8(state_dict):
            state_dict = decode_checkpoint_state_dict(
                state_dict, target_dtype=target_dtype
            )
        elif (
            state_dict is None
            and checkpoint_files
            and checkpoint_index_has_fp8(checkpoint_files)
        ):
            state_dict = decode_checkpoint_state_dict(
                read_checkpoint_tensors(checkpoint_files),
                target_dtype=target_dtype,
            )
            checkpoint_files = None

        selected = replace(
            load_config,
            weight_mapping=[
                *checkpoint_mapping(),
                *(load_config.weight_mapping or ()),
            ],
        )
        selected = canonical_checkpoint_load_config(
            model, state_dict, checkpoint_files, selected
        )
        return load_pretrained_model(
            model,
            state_dict,
            checkpoint_files,
            selected,
            expected_keys,
        )


class MistralLarge4TextModel(MistralLarge4PreTrainedModel):
    config_class = MistralLarge4TextConfig
    base_model_prefix = "model"
    input_modalities = ("text",)
    _can_record_outputs = {
        "hidden_states": MistralLarge4DecoderLayer,
        "attentions": OutputRecorder(MistralLarge4Attention, index=1),
        "router_logits": OutputRecorder(MistralLarge4Router, index=0),
    }

    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__(config)
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.layers = nn.ModuleList(
            MistralLarge4DecoderLayer(config, layer_idx)
            for layer_idx in range(config.layers_hidden)
        )
        self.norm = MistralLarge4RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.rotary_emb = MistralLarge4RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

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
        cu_seq_lens_q=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            embeddings = self.token_embedding(input_ids)
        else:
            embeddings = inputs_embeds
        if embeddings.ndim != 3:
            raise ValueError("inputs_embeds must have shape [batch, length, hidden]")
        batch, length, _ = embeddings.shape
        if use_cache:
            if cache is None:
                cache = MistralLarge4Cache(self.config)
            elif not isinstance(cache, MistralLarge4Cache):
                raise ValueError(
                    "MistralLarge4TextModel requires a MistralLarge4Cache"
                )
            active_cache = cache
        else:
            active_cache = None
        output_attentions = kwargs.get(
            "output_attentions", self.config.output_attentions
        )
        context = _prepare_context(
            attention_mask,
            position_ids,
            active_cache,
            batch,
            length,
            embeddings.device,
            cu_seq_lens_q,
            bool(output_attentions),
        )
        current_positions = context.positions[:, context.history_length :]
        cos, sin = self.rotary_emb(embeddings, current_positions)
        half = self.config.qk_rope_head_dim // 2
        cos_half = cos[..., :half]
        sin_half = sin[..., :half]
        hidden_states = embeddings
        kv_state = {}
        index_state = {}
        for layer in self.layers:
            hidden_states, kv_state, index_state = layer(
                hidden_states,
                position_ids=current_positions,
                attention_mask=context.valid,
                segments=context.segments,
                history_length=context.history_length,
                position_embeddings=(cos_half, sin_half),
                cache=active_cache,
                kv_state=kv_state,
                index_state=index_state,
                output_attentions=bool(output_attentions),
            )
        last_hidden_state = self.norm(hidden_states)
        if active_cache is not None:
            active_cache._valid = context.valid.detach()
            active_cache._segments = context.segments.detach()
            active_cache._positions = context.positions.detach()
            active_cache._last_count = (
                context.last_count.detach()
                if context.last_count is not None
                else None
            )
        return MoeModelOutputWithPast(
            last_hidden_state=last_hidden_state, cache=active_cache
        )


def _pair(value) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raise ValueError(f"Expected an integer or a pair of integers, got {value!r}")


def _normalize_image_sizes(image_sizes) -> list[tuple[int, int]]:
    if torch.is_tensor(image_sizes):
        raw = image_sizes.tolist()
    else:
        raw = list(image_sizes)
    sizes = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("image_sizes must contain (height, width) pairs")
        height, width = int(item[0]), int(item[1])
        if height <= 0 or width <= 0:
            raise ValueError("image_sizes entries must be positive")
        sizes.append((height, width))
    return sizes


class MistralLarge4VisionAttention(nn.Module):
    def __init__(self, config: MistralLarge4VisionConfig):
        super().__init__()
        self.heads = config.attention_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.scaling = self.head_dim**-0.5
        self.q = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.out = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        output_attentions: bool,
    ):
        batch, length, _ = hidden_states.shape
        shape = (batch, length, self.heads, self.head_dim)
        q = self.q(hidden_states).view(shape).transpose(1, 2)
        k = self.k(hidden_states).view(shape).transpose(1, 2)
        v = self.v(hidden_states).view(shape).transpose(1, 2)
        half = self.head_dim // 2
        cos_half = (
            cos.to(dtype=q.dtype, device=q.device)[..., :half]
            .unsqueeze(0)
            .unsqueeze(0)
        )
        sin_half = (
            sin.to(dtype=q.dtype, device=q.device)[..., :half]
            .unsqueeze(0)
            .unsqueeze(0)
        )

        def rotate(tensor: torch.Tensor) -> torch.Tensor:
            return _rotate_adjacent_prefix(
                tensor, cos_half, sin_half, start=0, width=self.head_dim
            )

        q = rotate(q)
        k = rotate(k)
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scaling
        scores = scores.masked_fill(
            ~attention_mask.unsqueeze(0).unsqueeze(0), float("-inf")
        )
        weights = torch.softmax(scores, dim=-1)
        attention = torch.matmul(weights, v)
        attention = attention.transpose(1, 2).reshape(
            batch, length, self.hidden_size
        )
        return self.out(attention), (weights if output_attentions else None)


class MistralLarge4VisionLayer(GradientCheckpointingLayer):
    def __init__(self, config: MistralLarge4VisionConfig):
        super().__init__()
        self.input_layernorm = MistralLarge4RMSNorm(
            config.hidden_size, 1e-5
        )
        self.post_attention_layernorm = MistralLarge4RMSNorm(
            config.hidden_size, 1e-5
        )
        self.self_attn = MistralLarge4VisionAttention(config)
        self.mlp = PixtralMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        output_attentions: bool,
    ):
        residual = hidden_states
        normalized = self.input_layernorm(hidden_states)
        attention_output, weights = self.self_attn(
            normalized,
            attention_mask,
            cos,
            sin,
            output_attentions,
        )
        hidden_states = residual + attention_output
        residual = hidden_states
        normalized = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(normalized)
        return hidden_states, weights


class MistralLarge4VisionModel(MistralLarge4PreTrainedModel):
    config_class = MistralLarge4VisionConfig
    base_model_prefix = "vision_tower"
    input_modalities = ("image",)

    def __init__(self, config: MistralLarge4VisionConfig):
        super().__init__(config)
        self.patch_size = _pair(config.patch_size)
        self.patch_embedding = nn.Conv2d(
            config.channels,
            config.hidden_size,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=False,
        )
        self.input_layernorm = MistralLarge4RMSNorm(
            config.hidden_size, 1e-5
        )
        self.layers = nn.ModuleList(
            MistralLarge4VisionLayer(config)
            for _ in range(config.layers_hidden)
        )
        self.rotary_emb = PixtralVisionRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        pixel_values: torch.Tensor,
        image_sizes=None,
        output_hidden_states=None,
        output_attentions=None,
        **kwargs,
    ):
        if pixel_values.ndim != 4:
            raise ValueError(
                "pixel_values must have shape [images, channels, height, width]"
            )
        patches = self.patch_embedding(
            pixel_values.to(dtype=self.patch_embedding.weight.dtype)
        )
        patch_height, patch_width = self.patch_size
        if image_sizes is None:
            grids = [
                (patches.shape[-2], patches.shape[-1])
            ] * patches.shape[0]
        else:
            sizes = _normalize_image_sizes(image_sizes)
            if len(sizes) != patches.shape[0]:
                raise ValueError(
                    "image_sizes must match the number of pixel_values images"
                )
            grids = [
                (height // patch_height, width // patch_width)
                for height, width in sizes
            ]
        tokens = []
        positions = []
        image_ids = []
        for index, (grid_height, grid_width) in enumerate(grids):
            if grid_height <= 0 or grid_width <= 0:
                raise ValueError("Image is smaller than one vision patch")
            tokens.append(
                patches[index, :, :grid_height, :grid_width]
                .flatten(1)
                .T
            )
            rows = torch.arange(
                grid_height, device=patches.device, dtype=torch.long
            )
            cols = torch.arange(
                grid_width, device=patches.device, dtype=torch.long
            )
            positions.append(torch.cartesian_prod(rows, cols))
            image_ids.append(
                torch.full(
                    (grid_height * grid_width,),
                    index,
                    dtype=torch.long,
                    device=patches.device,
                )
            )
        hidden_states = torch.cat(tokens, dim=0).unsqueeze(0)
        positions = torch.cat(positions, dim=0)
        image_ids = torch.cat(image_ids, dim=0)
        hidden_states = self.input_layernorm(hidden_states)
        cos, sin = self.rotary_emb(hidden_states, positions)
        attention_mask = image_ids.unsqueeze(0) == image_ids.unsqueeze(1)
        want_hidden = bool(
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        want_attentions = bool(
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        hidden_states_list = [hidden_states] if want_hidden else None
        attentions_list = [] if want_attentions else None
        for layer in self.layers:
            hidden_states, weights = layer(
                hidden_states,
                attention_mask,
                cos,
                sin,
                want_attentions,
            )
            if hidden_states_list is not None:
                hidden_states_list.append(hidden_states)
            if attentions_list is not None:
                attentions_list.append(weights)
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=None,
            hidden_states=(
                tuple(hidden_states_list)
                if hidden_states_list is not None
                else None
            ),
            attentions=(
                tuple(attentions_list)
                if attentions_list is not None
                else None
            ),
        )


class MistralLarge4PatchMerger(nn.Module):
    def __init__(self, config: MistralLarge4Config):
        super().__init__()
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = _pair(config.vision_config.patch_size)
        width = config.vision_config.hidden_size
        self.merging_layer = nn.Linear(
            width * self.spatial_merge_size**2, width, bias=False
        )

    def merge(self, features: torch.Tensor, image_sizes) -> torch.Tensor:
        width = features.shape[-1]
        patch_height, patch_width = self.patch_size
        merge = self.spatial_merge_size
        tiles = []
        offset = 0
        for height, width_px in image_sizes:
            grid_height = height // patch_height
            grid_width = width_px // patch_width
            count = grid_height * grid_width
            image = features[offset : offset + count]
            offset += count
            if image.shape[0] != count or count == 0:
                raise ValueError(
                    "Image feature rows do not match the image grid"
                )
            grid = image.reshape(grid_height, grid_width, width)
            image_tiles = []
            for row in range(0, grid_height, merge):
                for col in range(0, grid_width, merge):
                    if row + merge > grid_height or col + merge > grid_width:
                        continue
                    block = grid[row : row + merge, col : col + merge, :]
                    image_tiles.append(
                        block.permute(2, 0, 1).reshape(-1)
                    )
            if not image_tiles:
                raise ValueError(
                    "Image is smaller than the configured spatial merge tile"
                )
            tiles.extend(image_tiles)
        if offset != features.shape[0]:
            raise ValueError(
                "Image feature rows do not cover the provided image sizes"
            )
        return self.merging_layer(torch.stack(tiles, dim=0))


class MistralLarge4MultiModalProjector(nn.Module):
    def __init__(self, config: MistralLarge4Config):
        super().__init__()
        vision_width = config.vision_config.hidden_size
        text_width = config.text_config.hidden_size
        layers = config.vision_feature_layer
        count = len(layers) if isinstance(layers, list) else 1
        self.norm = MistralLarge4RMSNorm(
            vision_width, config.text_config.rms_norm_eps
        )
        self.patch_merger = MistralLarge4PatchMerger(config)
        self.linear_1 = nn.Linear(
            count * vision_width,
            text_width,
            bias=config.multimodal_projector_bias,
        )
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(
            text_width,
            text_width,
            bias=config.multimodal_projector_bias,
        )

    def forward(
        self, layer_features: list[torch.Tensor], image_sizes
    ) -> torch.Tensor:
        merged_layers = []
        for features in layer_features:
            normalized = self.norm(features)
            merged_layers.append(
                self.patch_merger.merge(normalized, image_sizes)
            )
        if len(merged_layers) == 1:
            combined = merged_layers[0]
        else:
            combined = torch.cat(merged_layers, dim=-1)
        hidden = self.linear_1(combined)
        hidden = self.act(hidden)
        return self.linear_2(hidden)


@dataclass
class MistralLarge4ImageFeatures(ModelOutput):
    pooler_output: list[torch.Tensor] | None = None


@dataclass
class MistralLarge4ModelOutputWithPast(MultimodalMoeBaseModelOutputWithPast):
    @property
    def image_hidden_states(self):
        if self.image_outputs is None:
            return None
        return self.image_outputs.pooler_output


@dataclass
class MistralLarge4CausalLMOutputWithPast(MultimodalMoeCausalLMOutputWithPast):
    @property
    def image_hidden_states(self):
        if self.image_outputs is None:
            return None
        return self.image_outputs.pooler_output


def _extract_image_features(value):
    if isinstance(value, MistralLarge4ImageFeatures):
        features = value.pooler_output
        if features is None:
            raise ValueError("Precomputed image outputs have no pooler_output")
        return list(features), value
    if isinstance(value, ModelOutput):
        keys = value.keys()
        if "pooler_output" not in keys:
            raise ValueError("Precomputed image outputs have no pooler_output")
        pooler = value["pooler_output"]
        features = _normalize_feature_list(pooler)
        return features, value
    if isinstance(value, dict):
        pooler = value.get("pooler_output")
        if pooler is None:
            raise ValueError("Precomputed image outputs have no pooler_output")
        features = _normalize_feature_list(pooler)
        return features, MistralLarge4ImageFeatures(pooler_output=features)
    if isinstance(value, (list, tuple)):
        features = list(value)
        return features, MistralLarge4ImageFeatures(pooler_output=features)
    raise ValueError("Unsupported precomputed image outputs")


def _normalize_feature_list(pooler) -> list[torch.Tensor]:
    if isinstance(pooler, torch.Tensor):
        if pooler.ndim == 3 and pooler.shape[0] == 1:
            return [pooler[0]]
        return [pooler]
    if isinstance(pooler, (list, tuple)):
        features = list(pooler)
    else:
        raise ValueError("Image pooler_output must be a tensor or a list")
    for feature in features:
        if not isinstance(feature, torch.Tensor) or feature.ndim != 2:
            raise ValueError(
                "Each image feature entry must be a 2D tensor of pooled rows"
            )
    return features


class MistralLarge4Model(MistralLarge4PreTrainedModel):
    config_class = MistralLarge4Config
    base_model_prefix = "model"
    input_modalities = ("image", "text")

    def __init__(self, config: MistralLarge4Config):
        super().__init__(config)
        self.vision_tower = MistralLarge4VisionModel(config.vision_config)
        self.multi_modal_projector = MistralLarge4MultiModalProjector(config)
        self.language_model = MistralLarge4TextModel(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    @can_return_tuple
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_sizes=None,
        vision_feature_layer=None,
        **kwargs,
    ):
        if vision_feature_layer is None:
            vision_feature_layer = self.config.vision_feature_layer
        if image_sizes is None:
            image_sizes = [
                [pixel_values.shape[-2], pixel_values.shape[-1]]
            ] * pixel_values.shape[0]
        sizes = _normalize_image_sizes(image_sizes)
        if len(sizes) != pixel_values.shape[0]:
            raise ValueError(
                "image_sizes must match the number of pixel_values images"
            )
        vision_output = self.vision_tower(
            pixel_values,
            image_sizes=sizes,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = vision_output.hidden_states
        if hidden_states is None:
            raise ValueError("Vision hidden states are required for projection")
        if isinstance(vision_feature_layer, int):
            requested_layers = [vision_feature_layer]
        else:
            requested_layers = list(vision_feature_layer)
        if not requested_layers:
            raise ValueError("vision_feature_layer must not be empty")
        selected = []
        for layer in requested_layers:
            if layer >= len(hidden_states) or layer < -len(hidden_states):
                raise ValueError(
                    f"vision_feature_layer {layer} is outside the vision depth"
                )
            selected.append(hidden_states[layer][0])
        projected = self.multi_modal_projector(selected, sizes)
        patch_height, patch_width = _pair(
            self.config.vision_config.patch_size
        )
        merge = self.config.spatial_merge_size
        counts = []
        for height, width in sizes:
            grid_height = height // patch_height
            grid_width = width // patch_width
            cells = (grid_height // merge) * (grid_width // merge)
            if cells <= 0:
                raise ValueError(
                    "Image is smaller than the configured patch and merge sizes"
                )
            counts.append(cells)
        if projected.shape[0] != sum(counts):
            raise ValueError("Projected image rows do not match image sizes")
        return MistralLarge4ImageFeatures(
            pooler_output=list(torch.split(projected, counts, dim=0))
        )

    def _prepare_inputs_with_images(
        self,
        input_ids,
        inputs_embeds,
        pixel_values,
        image_sizes,
        vision_feature_layer,
        mm_encoder_outputs,
    ):
        image_output = None
        features = None
        if mm_encoder_outputs is not None:
            if not isinstance(mm_encoder_outputs, dict):
                raise ValueError("mm_encoder_outputs must be a dictionary")
            entry = mm_encoder_outputs.get("image")
            if entry is not None:
                features, image_output = _extract_image_features(entry)
        if pixel_values is not None:
            if features is not None:
                raise ValueError(
                    "Pass either pixel_values or precomputed image outputs, not both"
                )
            image_output = self.get_image_features(
                pixel_values, image_sizes, vision_feature_layer
            )
            features = list(image_output.pooler_output)
        if features is None:
            features = []
        for feature in features:
            if not isinstance(feature, torch.Tensor) or feature.ndim != 2:
                raise ValueError(
                    "Each image feature entry must be a 2D tensor of pooled rows"
                )
        total_rows = sum(int(feature.shape[0]) for feature in features)
        if input_ids is not None:
            placeholder_mask = input_ids == self.config.image_token_index
        else:
            marker = self.get_input_embeddings().weight[
                self.config.image_token_index
            ]
            placeholder_mask = (inputs_embeds == marker).all(dim=-1)
        count = int(placeholder_mask.sum().item())
        if count != total_rows:
            raise ValueError(
                f"Image placeholder count {count} does not match projected image rows {total_rows}"
            )
        if total_rows > 0:
            projected = torch.cat(
                [
                    feature.to(
                        dtype=inputs_embeds.dtype, device=inputs_embeds.device
                    )
                    for feature in features
                ],
                dim=0,
            )
            if projected.shape[-1] != inputs_embeds.shape[-1]:
                raise ValueError(
                    "Projected image width does not match text embedding width"
                )
            inputs_embeds = inputs_embeds.masked_scatter(
                placeholder_mask.unsqueeze(-1), projected
            )
        return inputs_embeds, image_output

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        vision_feature_layer=None,
        use_cache=None,
        image_sizes=None,
        mm_encoder_outputs=None,
        cu_seq_lens_q=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        inputs_embeds, image_output = self._prepare_inputs_with_images(
            input_ids,
            inputs_embeds,
            pixel_values,
            image_sizes,
            vision_feature_layer,
            mm_encoder_outputs,
        )
        text_output = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            cu_seq_lens_q=cu_seq_lens_q,
            **kwargs,
        )
        return MistralLarge4ModelOutputWithPast(
            last_hidden_state=text_output.last_hidden_state,
            cache=text_output.cache,
            hidden_states=text_output.hidden_states,
            attentions=text_output.attentions,
            router_logits=text_output.router_logits,
            image_outputs=image_output,
        )


class MistralLarge4ForConditionalGeneration(
    MistralLarge4PreTrainedModel, GenerationMixin
):
    config_class = MistralLarge4Config
    base_model_prefix = "model"
    _tied_weights_keys = {}
    input_modalities = ("image", "text")
    _no_split_modules = [
        "MistralLarge4DecoderLayer",
        "MistralLarge4VisionLayer",
    ]

    def __init__(self, config: MistralLarge4Config):
        super().__init__(config)
        self.model = MistralLarge4Model(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab,
            bias=False,
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.model.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_sizes=None,
        vision_feature_layer=None,
        **kwargs,
    ):
        return self.model.get_image_features(
            pixel_values,
            image_sizes=image_sizes,
            vision_feature_layer=vision_feature_layer,
            **kwargs,
        )

    def _prepare_cache_for_generation(
        self,
        generation_config,
        model_kwargs,
        generation_mode,
        batch_size,
        max_cache_length,
    ):
        if generation_config.use_cache and model_kwargs.get("cache") is None:
            model_kwargs["cache"] = MistralLarge4Cache(self.config)
            return
        super()._prepare_cache_for_generation(
            generation_config,
            model_kwargs,
            generation_mode,
            batch_size,
            max_cache_length,
        )

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        image_sizes=None,
        mm_encoder_outputs=None,
        cu_seq_lens_q=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if input_ids is not None:
            batch, length = input_ids.shape
            device = input_ids.device
        else:
            batch, length = inputs_embeds.shape[:2]
            device = inputs_embeds.device
        query_valid = _query_validity(
            attention_mask, batch, length, device, cache
        )
        output = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            image_sizes=image_sizes,
            mm_encoder_outputs=mm_encoder_outputs,
            cu_seq_lens_q=cu_seq_lens_q,
            **kwargs,
        )
        hidden = slice_logits_to_keep(
            output.last_hidden_state, logits_to_keep
        )
        logits = self.lm_head(hidden)
        softcap = self.config.text_config.final_logit_softcapping
        if softcap is not None and softcap > 0:
            logits = softcap * torch.tanh(logits / softcap)
        selected_valid = _slice_query_valid(query_valid, logits_to_keep)
        logits = logits.masked_fill(
            ~selected_valid.unsqueeze(-1), 0.0
        )
        loss = (
            None
            if labels is None
            else self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab,
                **kwargs,
            )
        )
        return MistralLarge4CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
            router_logits=output.router_logits,
            image_outputs=output.image_outputs,
        )


class MistralLarge4ForCausalLM(MistralLarge4PreTrainedModel, GenerationMixin):
    config_class = MistralLarge4TextConfig
    base_model_prefix = "model"
    _tied_weights_keys = {}
    input_modalities = ("text",)
    _no_split_modules = ["MistralLarge4DecoderLayer"]

    def __init__(self, config: MistralLarge4TextConfig):
        super().__init__(config)
        self.model = MistralLarge4TextModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab, bias=False
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def _prepare_cache_for_generation(
        self,
        generation_config,
        model_kwargs,
        generation_mode,
        batch_size,
        max_cache_length,
    ):
        if generation_config.use_cache and model_kwargs.get("cache") is None:
            model_kwargs["cache"] = MistralLarge4Cache(self.config)
            return
        super()._prepare_cache_for_generation(
            generation_config,
            model_kwargs,
            generation_mode,
            batch_size,
            max_cache_length,
        )

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        cu_seq_lens_q=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if input_ids is not None:
            batch, length = input_ids.shape
            device = input_ids.device
        else:
            batch, length = inputs_embeds.shape[:2]
            device = inputs_embeds.device
        query_valid = _query_validity(
            attention_mask, batch, length, device, cache
        )
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cu_seq_lens_q=cu_seq_lens_q,
            **kwargs,
        )
        hidden = slice_logits_to_keep(
            output.last_hidden_state, logits_to_keep
        )
        logits = self.lm_head(hidden)
        softcap = self.config.final_logit_softcapping
        if softcap is not None and softcap > 0:
            logits = softcap * torch.tanh(logits / softcap)
        selected_valid = _slice_query_valid(query_valid, logits_to_keep)
        logits = logits.masked_fill(
            ~selected_valid.unsqueeze(-1), 0.0
        )
        loss = (
            None
            if labels is None
            else self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab,
                **kwargs,
            )
        )
        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
            router_logits=output.router_logits,
        )
