# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Step-5 Preview text, vision and multimodal modeling."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.model_nodes import describe_text_model, inherit_module_node
from gptqmodel_torch.nn import apply_rotary_prefix, rotate_adjacent_pairs

from ..native.auto import NativePreTrainedModel
from ..native.auto.checkpoint import canonical_checkpoint_load_config
from ..rotary import PatternRotaryEmbedding
from ..runtime import (
    BaseModelOutputWithPast,
    Cache,
    CacheLayerMixin,
    CausalLMOutputWithPast,
    GenerationMixin,
    GradientCheckpointingLayer,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    load_pretrained_model,
    merge_with_config_defaults,
    slice_logits_to_keep,
    use_experts_implementation,
)
from ..runtime import initialization as init
from .checkpoint import checkpoint_mapping
from .configuration_step5 import (
    Step5Config,
    Step5TextConfig,
    Step5VisionConfig,
)


def _dtype_from_norm_name(name: str) -> torch.dtype:
    if name in {"fp32", "float32", "float"}:
        return torch.float32
    if name in {"fp16", "float16"}:
        return torch.float16
    return torch.bfloat16


class Step5RMSNorm(nn.Module):
    """Zero-centered RMSNorm computed in FP32 and rounded to the activation dtype."""

    def __init__(
        self,
        hidden_size: int,
        eps: float,
        zero_centered: bool = True,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = float(eps)
        self.zero_centered = bool(zero_centered)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        values = hidden_states.float()
        normalized = values * torch.rsqrt(
            values.square().mean(dim=-1, keepdim=True) + self.variance_epsilon
        )
        scale = self.weight.float()
        if self.zero_centered:
            scale = scale + 1.0
        target = hidden_states.dtype if out_dtype is None else out_dtype
        return (normalized * scale).to(target)


class Step5LayerNorm(nn.LayerNorm):
    """LayerNorm used by the sparse indexer K path."""

    pass


class Step5RotaryEmbedding(PatternRotaryEmbedding):
    pass


class Step5LayerScale(nn.Module):
    def __init__(self, width: int, init_value: float):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((width,), float(init_value)))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * self.gamma


class Step5CacheLayer(CacheLayerMixin):
    """Per-layer KV and sparse-indexer state."""

    is_croppable = True
    is_compileable = False
    is_sliding = False

    def __init__(self, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        self.is_sliding = layer_type == "sliding_attention"
        self.index_keys: torch.Tensor | None = None
        self.index_logits: torch.Tensor | None = None
        self.positions: torch.Tensor | None = None
        self.valid: torch.Tensor | None = None

    def lazy_initialization(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        index_keys: torch.Tensor | None = None,
        index_logits: torch.Tensor | None = None,
    ) -> None:
        self.device = key_states.device
        batch, heads, _, head_dim = key_states.shape
        self.keys = torch.empty(
            (batch, heads, 0, head_dim),
            dtype=key_states.dtype,
            device=key_states.device,
        )
        self.values = torch.empty(
            (batch, heads, 0, value_states.shape[-1]),
            dtype=value_states.dtype,
            device=value_states.device,
        )
        if positions is not None:
            self.positions = torch.empty(
                (batch, 0),
                dtype=positions.dtype,
                device=positions.device,
            )
        if valid is not None:
            self.valid = torch.empty(
                (batch, 0),
                dtype=valid.dtype,
                device=valid.device,
            )
        if index_keys is not None:
            self.index_keys = torch.empty(
                (batch, 0, index_keys.shape[-1]),
                dtype=index_keys.dtype,
                device=index_keys.device,
            )
        if index_logits is not None:
            self.index_logits = torch.empty(
                (batch, 0, index_logits.shape[-1]),
                dtype=index_logits.dtype,
                device=index_logits.device,
            )
        self.is_initialized = True

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        index_keys: torch.Tensor | None = None,
        index_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(
                key_states,
                value_states,
                positions=positions,
                valid=valid,
                index_keys=index_keys,
                index_logits=index_logits,
            )
        self.keys = torch.cat((self.keys, key_states), dim=2)
        self.values = torch.cat((self.values, value_states), dim=2)
        if positions is not None:
            self.positions = torch.cat((self.positions, positions), dim=1)
        if valid is not None:
            self.valid = torch.cat((self.valid, valid), dim=1)
        if index_keys is not None:
            self.index_keys = torch.cat((self.index_keys, index_keys), dim=1)
        if index_logits is not None:
            self.index_logits = torch.cat(
                (self.index_logits, index_logits), dim=1
            )
        return self.keys, self.values

    def get_seq_length(self) -> int:
        if not self.is_initialized or self.keys.numel() == 0:
            return 0
        return self.keys.shape[2]

    def get_max_length(self) -> int:
        return -1

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    @property
    def batch_size(self) -> int:
        return -1 if self.keys is None else self.keys.shape[0]

    def reset(self) -> None:
        self.keys = None
        self.values = None
        self.index_keys = None
        self.index_logits = None
        self.positions = None
        self.valid = None
        self.is_initialized = False

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError("Step5CacheLayer.crop expects a non-positive count")
        if tokens_to_remove == 0 or not self.is_initialized:
            return
        remove = -tokens_to_remove
        length = self.get_seq_length()
        if remove > length:
            raise ValueError("Step5 cache cannot crop beyond its current length")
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
        if self.index_logits is not None:
            self.index_logits = self.index_logits[:, :keep, :]
        if self.positions is not None:
            self.positions = self.positions[:, :keep]
        if self.valid is not None:
            self.valid = self.valid[:, :keep]

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        if not self.is_initialized:
            return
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
        if self.index_logits is not None:
            self.index_logits = self.index_logits.index_select(
                0, beam_idx.to(self.index_logits.device)
            )
        if self.positions is not None:
            self.positions = self.positions.index_select(
                0, beam_idx.to(self.positions.device)
            )
        if self.valid is not None:
            self.valid = self.valid.index_select(
                0, beam_idx.to(self.valid.device)
            )

    def batch_repeat_interleave(self, repeats: int) -> None:
        if not self.is_initialized:
            return
        if self.keys is not None:
            self.keys = self.keys.repeat_interleave(repeats, dim=0)
        if self.values is not None:
            self.values = self.values.repeat_interleave(repeats, dim=0)
        if self.index_keys is not None:
            self.index_keys = self.index_keys.repeat_interleave(
                repeats, dim=0
            )
        if self.index_logits is not None:
            self.index_logits = self.index_logits.repeat_interleave(
                repeats, dim=0
            )
        if self.positions is not None:
            self.positions = self.positions.repeat_interleave(repeats, dim=0)
        if self.valid is not None:
            self.valid = self.valid.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if not self.is_initialized:
            return
        if self.keys is not None:
            self.keys = self.keys.index_select(
                0, indices.to(self.keys.device)
            )
        if self.values is not None:
            self.values = self.values.index_select(
                0, indices.to(self.values.device)
            )
        if self.index_keys is not None:
            self.index_keys = self.index_keys.index_select(
                0, indices.to(self.index_keys.device)
            )
        if self.index_logits is not None:
            self.index_logits = self.index_logits.index_select(
                0, indices.to(self.index_logits.device)
            )
        if self.positions is not None:
            self.positions = self.positions.index_select(
                0, indices.to(self.positions.device)
            )
        if self.valid is not None:
            self.valid = self.valid.index_select(
                0, indices.to(self.valid.device)
            )

    def offload(self) -> None:
        if self.keys is not None:
            self.keys = self.keys.to("cpu", non_blocking=True)
        if self.values is not None:
            self.values = self.values.to("cpu", non_blocking=True)
        if self.index_keys is not None:
            self.index_keys = self.index_keys.to("cpu", non_blocking=True)
        if self.index_logits is not None:
            self.index_logits = self.index_logits.to(
                "cpu", non_blocking=True
            )
        if self.positions is not None:
            self.positions = self.positions.to(
                "cpu", non_blocking=True
            )
        if self.valid is not None:
            self.valid = self.valid.to(
                "cpu", non_blocking=True
            )

    def prefetch(self) -> None:
        if self.keys is not None and self.keys.device != self.device:
            self.keys = self.keys.to(self.device, non_blocking=True)
        if self.values is not None and self.values.device != self.device:
            self.values = self.values.to(self.device, non_blocking=True)
        if (
            self.index_keys is not None
            and self.index_keys.device != self.device
        ):
            self.index_keys = self.index_keys.to(
                self.device, non_blocking=True
            )
        if (
            self.index_logits is not None
            and self.index_logits.device != self.device
        ):
            self.index_logits = self.index_logits.to(
                self.device, non_blocking=True
            )
        if (
            self.positions is not None
            and self.positions.device != self.device
        ):
            self.positions = self.positions.to(
                self.device, non_blocking=True
            )
        if self.valid is not None and self.valid.device != self.device:
            self.valid = self.valid.to(self.device, non_blocking=True)


class Step5Cache(Cache):
    """Cache for Step-5 raw KV plus sparse-indexer K/Z state."""

    def __init__(self, config: Step5Config | Step5TextConfig):
        text_config = (
            config.text_config
            if isinstance(config, Step5Config)
            else config
        )
        self.config = text_config
        layers = [
            Step5CacheLayer(text_config.layer_types[index])
            for index in range(text_config.layers_hidden)
        ]
        super().__init__(layers=layers)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *,
        positions: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        index_keys: torch.Tensor | None = None,
        index_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.layers[layer_idx].update(
            key_states,
            value_states,
            positions=positions,
            valid=valid,
            index_keys=index_keys,
            index_logits=index_logits,
        )

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_mask_sizes(
        self, query_length: int, layer_idx: int
    ) -> tuple[int, int]:
        return self.layers[layer_idx].get_mask_sizes(query_length)

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def crop(self, tokens_to_remove: int) -> None:
        for layer in self.layers:
            layer.crop(tokens_to_remove)

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        for layer in self.layers:
            layer.reorder_cache(beam_idx)

    def batch_repeat_interleave(self, repeats: int) -> None:
        for layer in self.layers:
            layer.batch_repeat_interleave(repeats)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        for layer in self.layers:
            layer.batch_select_indices(indices)

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()


def compress_indexer_blocks(
    index_keys: torch.Tensor,
    index_logits: torch.Tensor,
    positions: torch.Tensor,
    valid: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress complete indexer regions to FP8-quantized BF16 summaries."""

    batch, length, width = index_keys.shape
    if positions.shape != (batch, length) or valid.shape != (batch, length):
        raise ValueError("positions and valid must match the indexer token shape")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    positions = positions.long()
    valid = valid.bool()
    nonnegative = positions >= 0
    block_ids = torch.where(nonnegative, positions // block_size, 0)
    slots = torch.where(nonnegative, positions % block_size, 0)
    max_block = int(block_ids[valid & nonnegative].max().item()) + 1 if (valid & nonnegative).any() else 0
    if max_block == 0:
        return (
            index_keys.new_zeros((batch, 0, width), dtype=torch.float32),
            torch.zeros((batch, 0), dtype=torch.bool, device=index_keys.device),
        )
    table = torch.full(
        (batch, max_block, block_size),
        -1,
        dtype=torch.long,
        device=index_keys.device,
    )
    mask = valid & nonnegative
    batch_ids = torch.arange(batch, device=index_keys.device)[:, None].expand_as(positions)
    token_ids = torch.arange(length, device=index_keys.device)[None, :].expand_as(positions)
    table[batch_ids[mask], block_ids[mask], slots[mask]] = token_ids[mask]
    complete = (table >= 0).all(dim=-1)
    safe = table.clamp_min(0)
    flat = safe.reshape(batch, -1)
    keys = index_keys.float().gather(
        1, flat[..., None].expand(-1, -1, width)
    ).reshape(batch, max_block, block_size, width)
    logits = index_logits.float().gather(
        1, flat[..., None].expand(-1, -1, width)
    ).reshape(batch, max_block, block_size, width)
    weights = torch.softmax(logits, dim=2)
    summary = (weights * keys).sum(dim=2)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    summary = summary.bfloat16().float().clamp(-fp8_max, fp8_max)
    summary = summary.to(torch.float8_e4m3fn).float()
    summary = summary.masked_fill(~complete.unsqueeze(-1), 0.0)
    return summary, complete


def select_indexer_blocks(
    scores: torch.Tensor,
    query_block: torch.Tensor,
    complete: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Select stable top-k historical regions per provider group.

    ``scores`` is ``[batch, providers, queries, blocks]``. Equal scores retain
    the lower original block id; the current query block is never selected.
    """

    if topk <= 0:
        raise ValueError("topk must be positive")
    batch, groups, queries, blocks = scores.shape
    if query_block.shape != (batch, queries):
        raise ValueError("query_block must have shape [batch, queries]")
    if complete.shape != (batch, blocks):
        raise ValueError("complete must have shape [batch, blocks]")
    device = scores.device
    block_ids = torch.arange(blocks, device=device)
    eligible = (
        complete[:, None, None, :]
        & (block_ids[None, None, None, :] < query_block[:, None, :, None])
    )
    masked = scores.float().masked_fill(~eligible, -float("inf"))
    order = torch.argsort(masked, dim=-1, descending=True, stable=True)
    counts = eligible.sum(dim=-1)
    ranks = torch.arange(topk, device=device)
    if order.shape[-1] < topk:
        padding = torch.full(
            (*order.shape[:-1], topk - order.shape[-1]),
            blocks,
            dtype=order.dtype,
            device=device,
        )
        order = torch.cat((order, padding), dim=-1)
    selected = order[..., :topk]
    valid = ranks[None, None, None, :] < counts.unsqueeze(-1)
    selected = selected.masked_fill(~valid, -1)
    sort_key = selected.masked_fill(selected < 0, blocks)
    sort_key = torch.sort(sort_key, dim=-1, stable=True).values
    return sort_key.masked_fill(sort_key >= blocks, -1)


def _swiglu(
    gate: torch.Tensor, up: torch.Tensor, limit: float | None
) -> torch.Tensor:
    gate_f = gate.float()
    up_f = up.float()
    gate_f = F.silu(gate_f)
    if limit is not None:
        gate_f = gate_f.clamp(max=limit)
        up_f = up_f.clamp(min=-limit, max=limit)
    return (gate_f * up_f).to(gate.dtype)


class Step5MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        limit: float | None,
    ):
        super().__init__()
        self.gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.limit = limit

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down(
            _swiglu(self.gate(hidden_states), self.up(hidden_states), self.limit)
        )


class Step5Router(nn.Module):
    def __init__(self, config: Step5TextConfig):
        super().__init__()
        self.num_experts = config.experts
        self.top_k = config.experts_per_token
        self.scaling = config.moe_router_scaling_factor
        self.renormalize = config.norm_expert_weight
        self.use_router_bias = config.use_moe_router_bias
        self.hidden_size = config.hidden_size
        self.weight = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size)
        )
        self.bias = nn.Parameter(
            torch.zeros(self.num_experts, dtype=torch.float32)
        )

    def forward(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, self.hidden_size).float()
        logits = F.linear(flat, self.weight.float())
        scores = logits.sigmoid()
        selection = (
            scores + self.bias.float()
            if self.use_router_bias
            else scores
        )
        order = torch.argsort(
            selection, dim=-1, descending=True, stable=True
        )[:, : self.top_k]
        selected = scores.gather(1, order)
        if self.renormalize:
            selected = selected / selected.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-20)
        weights = selected
        weights = weights * self.scaling
        return logits, weights, order


@use_experts_implementation
class Step5Experts(nn.Module):
    def __init__(self, config: Step5TextConfig, layer_idx: int):
        super().__init__()
        self.num_experts = config.experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.expert_width
        self.limit = config.swiglu_limits[layer_idx]
        self.gate = nn.Parameter(
            torch.empty(
                self.num_experts, self.intermediate_dim, self.hidden_dim
            )
        )
        self.up = nn.Parameter(
            torch.empty(
                self.num_experts, self.intermediate_dim, self.hidden_dim
            )
        )
        self.down = nn.Parameter(
            torch.empty(
                self.num_experts, self.hidden_dim, self.intermediate_dim
            )
        )

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return _swiglu(gate, up, self.limit)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros_like(hidden_states)
        for expert in range(self.num_experts):
            slots, tokens = torch.where(top_k_index.T == expert)
            if tokens.numel() == 0:
                continue
            selected = hidden_states[tokens]
            gate = F.linear(selected, self.gate[expert])
            up = F.linear(selected, self.up[expert])
            gated = self._apply_gate(torch.cat((gate, up), dim=-1))
            update = F.linear(gated, self.down[expert])
            weight = top_k_weights[tokens, slots, None].to(update.dtype)
            output.index_add_(0, tokens, update * weight)
        return output


class Step5MoEBlock(nn.Module):
    def __init__(self, config: Step5TextConfig, layer_idx: int):
        super().__init__()
        self.router = Step5Router(config)
        self.experts = Step5Experts(config, layer_idx)
        self.shared_experts = Step5MLP(
            config.hidden_size,
            config.shared_expert_width,
            config.swiglu_limits_shared[layer_idx],
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1])
        _, weights, indices = self.router(flat)
        routed = self.experts(flat, indices, weights)
        shared = self.shared_experts(flat)
        return (routed + shared).reshape(shape)


def _indexer_rope(
    tensor: torch.Tensor,
    positions: torch.Tensor,
    theta: float,
    rope_dim: int,
) -> torch.Tensor:
    if rope_dim <= 0:
        return tensor
    inv_freq = theta ** (
        -torch.arange(0, rope_dim, 2, device=tensor.device, dtype=torch.float32)
        / rope_dim
    )
    angles = positions.float()[..., None] * inv_freq
    cos = torch.cat((angles, angles), dim=-1).cos()
    sin = torch.cat((angles, angles), dim=-1).sin()
    cos = cos[:, :, None, :] if tensor.dim() == 4 else cos[:, :, :]
    sin = sin[:, :, None, :] if tensor.dim() == 4 else sin[:, :, :]
    return apply_rotary_prefix(tensor, cos, sin)


class Step5Indexer(nn.Module):
    def __init__(self, config: Step5TextConfig, layer_idx: int):
        super().__init__()
        sparse = config.sparse_config
        if sparse.sparse_indexer_num_k_heads != 1:
            raise ValueError(
                "Step5 sparse indexer currently requires one K head"
            )
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = sparse.sparse_indexer_num_heads
        self.proxy_dim = sparse.proxy_dim
        self.rope_dim = (
            sparse.sparse_indexer_rope_dim
            if sparse.sparse_indexer_use_rope
            else 0
        )
        self.q = nn.Linear(
            config.hidden_size, self.num_heads * self.proxy_dim, bias=False
        )
        self.k = nn.Linear(config.hidden_size, self.proxy_dim, bias=False)
        self.z = nn.Linear(config.hidden_size, self.proxy_dim, bias=False)
        self.w = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.q_norm = Step5RMSNorm(
            self.proxy_dim,
            config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )
        self.k_norm = Step5LayerNorm(
            self.proxy_dim, eps=config.rms_norm_eps
        )

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = hidden_states.shape
        q = self.q(hidden_states).view(
            batch, length, self.num_heads, self.proxy_dim
        )
        k = self.k(hidden_states).view(batch, length, self.proxy_dim)
        z = self.z(hidden_states).view(batch, length, self.proxy_dim)
        w = self.w(hidden_states.to(self.w.weight.dtype)).view(
            batch, length, self.num_heads
        )
        q = self.q_norm(q)
        k = self.k_norm(k.to(self.k_norm.weight.dtype)).to(k.dtype)
        theta = self.config.rope_theta[self.layer_idx]
        q = _indexer_rope(q, positions, theta, self.rope_dim)
        k = _indexer_rope(k, positions, theta, self.rope_dim)
        return q, k, z, w


def score_indexer_regions(
    q: torch.Tensor,
    weights: torch.Tensor,
    summaries: torch.Tensor,
    providers: int,
    heads_per_provider: int,
) -> torch.Tensor:
    """Return provider-grouped weighted-ReLU block scores."""

    q8 = q.to(torch.float8_e4m3fn).float()
    scores = []
    for provider in range(providers):
        start = provider * heads_per_provider
        end = start + heads_per_provider
        q_group = q8[..., start:end, :]
        w_group = weights[..., start:end]
        products = torch.relu(
            torch.einsum("bqhp,bnp->bqhn", q_group, summaries)
        )
        scores.append((products * w_group[..., None]).sum(dim=2))
    return torch.stack(scores, dim=1)


def _allowed_mask(mask: torch.Tensor | None) -> torch.Tensor | None:
    if mask is None or mask.dtype == torch.bool:
        allowed = mask
    else:
        allowed = mask > -1e4
    if allowed is None:
        return None
    if allowed.dim() == 2:
        return allowed[None, None]
    if allowed.dim() == 3:
        return allowed[:, None]
    return allowed


def _block_token_table(
    positions: torch.Tensor,
    valid: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    batch, length = positions.shape
    positions = positions.long()
    valid = valid.bool()
    nonnegative = positions >= 0
    block_ids = torch.where(nonnegative, positions // block_size, 0)
    slots = torch.where(nonnegative, positions % block_size, 0)
    mask = valid & nonnegative
    max_block = (
        int(block_ids[mask].max().item()) + 1 if mask.any() else 0
    )
    if max_block == 0:
        return torch.full(
            (batch, 0, block_size),
            -1,
            dtype=torch.long,
            device=positions.device,
        )
    table = torch.full(
        (batch, max_block, block_size),
        -1,
        dtype=torch.long,
        device=positions.device,
    )
    batch_ids = (
        torch.arange(batch, device=positions.device)[:, None].expand_as(
            positions
        )
    )
    token_ids = (
        torch.arange(length, device=positions.device)[None, :].expand_as(
            positions
        )
    )
    table[batch_ids[mask], block_ids[mask], slots[mask]] = token_ids[mask]
    return table


class Step5Attention(nn.Module):
    def __init__(self, config: Step5TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.head_dim = config.head_dim
        self.num_heads = config.attention_heads
        self.num_kv_heads = config.key_value_heads
        self.num_groups = self.num_heads // self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.sparse = (
            self.layer_type == "full_attention"
            and config.sparse_config.enabled
            and self.layer_type in config.sparse_config.apply_to_layer_types
        )
        q_width = self.num_heads * self.head_dim
        kv_width = self.num_kv_heads * self.head_dim
        self.q = nn.Linear(config.hidden_size, q_width, bias=False)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.out = nn.Linear(q_width, config.hidden_size, bias=False)
        self.use_head_wise_attn_gate = config.use_head_wise_attn_gate
        if self.use_head_wise_attn_gate:
            self.gate = nn.Linear(
                config.hidden_size, self.num_heads, bias=False
            )
        self.q_norm = Step5RMSNorm(
            self.head_dim,
            config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )
        self.k_norm = Step5RMSNorm(
            self.head_dim,
            config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )
        if self.sparse:
            sparse = config.sparse_config
            if sparse.num_provider_groups != self.num_kv_heads:
                raise ValueError(
                    "sparse_config.num_provider_groups must equal num_attention_groups"
                )
            self.indexer = Step5Indexer(config, layer_idx)
            self.ssmax_s = nn.Parameter(
                torch.zeros(self.num_heads, dtype=torch.float32),
                requires_grad=False,
            )

    def _dense_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None,
        output_attentions: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, _, length, _ = query.shape
        allowed = _allowed_mask(mask)
        attention_weights = (
            query.new_empty((*query.shape[:-1], key.shape[-2]))
            if output_attentions else None
        )
        outputs = []
        chunk = 16
        for start in range(0, length, chunk):
            end = min(start + chunk, length)
            q_chunk = query[:, :, start:end]
            mask_chunk = None if allowed is None else allowed[:, :, start:end]
            group_outputs = []
            for group in range(self.num_kv_heads):
                heads = slice(group * self.num_groups, (group + 1) * self.num_groups)
                q_group = q_chunk[:, heads]
                k_group = key[:, group]
                v_group = value[:, group]
                scores = torch.einsum(
                    "bhqd,bkd->bhqk", q_group, k_group
                ) * self.scaling
                if mask_chunk is not None:
                    scores = scores.masked_fill(
                        ~mask_chunk, torch.finfo(scores.dtype).min
                    )
                probs = torch.softmax(scores.float(), dim=-1).to(
                    scores.dtype
                )
                if mask_chunk is not None:
                    probs = probs.masked_fill(~mask_chunk, 0.0)
                if attention_weights is not None:
                    attention_weights[:, heads, start:end] = probs
                group_outputs.append(
                    torch.einsum("bhqk,bkd->bhqd", probs, v_group)
                )
            outputs.append(torch.cat(group_outputs, dim=1))
        if not outputs:
            return query.new_empty((batch, self.num_heads, 0, self.head_dim)), attention_weights
        return torch.cat(outputs, dim=2), attention_weights

    def _sparse_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None,
        *,
        index_query: torch.Tensor,
        index_weights: torch.Tensor,
        index_keys: torch.Tensor,
        index_logits: torch.Tensor,
        all_positions: torch.Tensor,
        all_valid: torch.Tensor,
        positions: torch.Tensor,
        output_attentions: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        sparse = self.config.sparse_config
        block_size = sparse.region_block_size
        summaries, complete = compress_indexer_blocks(
            index_keys,
            index_logits,
            all_positions,
            all_valid,
            block_size,
        )
        scale = sparse.heads_per_provider**-0.5
        weights = index_weights.float() * scale
        scores = score_indexer_regions(
            index_query,
            weights,
            summaries,
            sparse.num_provider_groups,
            sparse.heads_per_provider,
        )
        query_block = torch.div(
            positions.long(), block_size, rounding_mode="floor"
        )
        selected = select_indexer_blocks(
            scores, query_block, complete, sparse.topk
        )
        table = _block_token_table(
            all_positions, all_valid, block_size
        )
        block_count = table.shape[1]
        attention_weights = (
            query.new_zeros((*query.shape[:-1], key.shape[-2]))
            if output_attentions else None
        )
        if block_count == 0:
            return query.new_zeros(query.shape), attention_weights
        allowed = _allowed_mask(mask)
        if allowed is not None and allowed.shape[1] != 1:
            allowed = allowed[:, :1]
        batch, _, length, _ = query.shape
        total_length = key.shape[-2]
        outputs = []
        chunk = 8
        for start in range(0, length, chunk):
            end = min(start + chunk, length)
            q_chunk = query[:, :, start:end]
            positions_chunk = positions[:, start:end]
            mask_chunk = (
                None if allowed is None else allowed[:, :, start:end]
            )
            group_outputs = []
            for group in range(self.num_kv_heads):
                heads = slice(group * self.num_groups, (group + 1) * self.num_groups)
                q_group = q_chunk[:, heads]
                selected_group = selected[:, group, start:end, :]
                selected_safe = selected_group.clamp(0, block_count - 1)
                selected_flat = selected_safe.reshape(batch, -1)
                hist_tokens = torch.gather(
                    table,
                    1,
                    selected_flat[:, :, None].expand(
                        -1, -1, block_size
                    ),
                )
                hist_tokens = hist_tokens.reshape(
                    batch, end - start, sparse.topk, block_size
                )
                hist_tokens = hist_tokens.masked_fill(
                    selected_group.unsqueeze(-1) < 0, -1
                ).flatten(2)
                current_block = torch.div(
                    positions_chunk.long(),
                    block_size,
                    rounding_mode="floor",
                ).clamp(0, block_count - 1)
                current_tokens = torch.gather(
                    table,
                    1,
                    current_block[:, :, None].expand(-1, -1, block_size),
                )
                token_ids = torch.cat(
                    (hist_tokens, current_tokens), dim=2
                )
                token_valid = token_ids >= 0
                safe_ids = token_ids.clamp_min(0)
                k_group = key[:, group]
                v_group = value[:, group]
                gather_index = safe_ids.unsqueeze(-1).expand(
                    -1, -1, -1, self.head_dim
                )
                k_gathered = torch.gather(
                    k_group[:, None, :, :].expand(
                        batch, end - start, total_length, self.head_dim
                    ),
                    2,
                    gather_index,
                )
                v_gathered = torch.gather(
                    v_group[:, None, :, :].expand(
                        batch, end - start, total_length, self.head_dim
                    ),
                    2,
                    gather_index,
                )
                scores = torch.einsum(
                    "bhqd,bqsd->bhqs", q_group, k_gathered
                ) * self.scaling
                allowed_gather = token_valid
                if mask_chunk is not None:
                    gathered_mask = torch.gather(
                        mask_chunk.expand(-1, -1, -1, total_length),
                        3,
                        safe_ids.unsqueeze(1).expand(
                            -1, 1, -1, -1
                        ),
                    ).squeeze(1)
                    allowed_gather = allowed_gather & gathered_mask
                scores = scores.masked_fill(
                    ~allowed_gather.unsqueeze(1),
                    torch.finfo(scores.dtype).min,
                )
                probs = torch.softmax(scores.float(), dim=-1).to(
                    scores.dtype
                )
                probs = probs.masked_fill(~allowed_gather.unsqueeze(1), 0.0)
                if attention_weights is not None:
                    indices = safe_ids.unsqueeze(1).expand_as(probs)
                    attention_weights[:, heads, start:end].scatter_add_(3, indices, probs)
                group_outputs.append(
                    torch.einsum("bhqs,bqsd->bhqd", probs, v_gathered)
                )
            outputs.append(torch.cat(group_outputs, dim=1))
        if not outputs:
            return query.new_empty((batch, self.num_heads, 0, self.head_dim)), attention_weights
        return torch.cat(outputs, dim=2), attention_weights

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache: Step5Cache | None,
        positions: torch.Tensor,
        valid: torch.Tensor,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, length, _ = hidden_states.shape
        q = self.q(hidden_states).view(
            batch, length, self.num_heads, self.head_dim
        )
        k = self.k(hidden_states).view(
            batch, length, self.num_kv_heads, self.head_dim
        )
        v = self.v(hidden_states).view(
            batch, length, self.num_kv_heads, self.head_dim
        )
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = position_embeddings
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        q = apply_rotary_prefix(q, cos, sin)
        k = apply_rotary_prefix(k, cos, sin)

        index_query = index_weights = index_keys = index_logits = None
        if self.sparse:
            (
                index_query,
                index_keys,
                index_logits,
                index_weights,
            ) = self.indexer(hidden_states, positions)

        if cache is not None:
            key_all, value_all = cache.update(
                k,
                v,
                self.layer_idx,
                positions=positions,
                valid=valid,
                index_keys=index_keys,
                index_logits=index_logits,
            )
            layer = cache.layers[self.layer_idx]
            all_positions = layer.positions
            all_valid = layer.valid
            cached_index_keys = layer.index_keys
            cached_index_logits = layer.index_logits
        else:
            key_all, value_all = k, v
            all_positions = positions
            all_valid = valid
            cached_index_keys = index_keys
            cached_index_logits = index_logits

        if self.sparse:
            context, attention_weights = self._sparse_attention(
                q,
                key_all,
                value_all,
                attention_mask,
                index_query=index_query,
                index_weights=index_weights,
                index_keys=cached_index_keys,
                index_logits=cached_index_logits,
                all_positions=all_positions,
                all_valid=all_valid,
                positions=positions,
                output_attentions=output_attentions,
            )
        else:
            context, attention_weights = self._dense_attention(
                q, key_all, value_all, attention_mask, output_attentions
            )

        if self.use_head_wise_attn_gate:
            gate = self.gate(hidden_states).sigmoid()
            context = context * gate.transpose(1, 2).unsqueeze(-1)
        context = context.transpose(1, 2).reshape(
            batch, length, self.num_heads * self.head_dim
        )
        return self.out(context), attention_weights


class Step5DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Step5TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.self_attn = Step5Attention(config, layer_idx)
        if layer_idx in config.moe_layer_list:
            self.mlp = Step5MoEBlock(config, layer_idx)
        else:
            self.mlp = Step5MLP(
                config.hidden_size,
                config.intermediate_size,
                config.swiglu_limits_shared[layer_idx],
            )
        self.input_layernorm = Step5RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )
        self.post_attention_layernorm = Step5RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: Step5Cache | None = None,
        position_ids: torch.Tensor | None = None,
        valid: torch.Tensor | None = None,
        activation_dtype: torch.dtype | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        if position_ids is None:
            raise ValueError("Step5 decoder layers require position_ids")
        if valid is None:
            valid = torch.ones(
                position_ids.shape,
                dtype=torch.bool,
                device=position_ids.device,
            )
        if activation_dtype is None:
            activation_dtype = hidden_states.dtype
        residual = hidden_states
        normed = self.input_layernorm(
            residual, out_dtype=activation_dtype
        )
        attention, _ = self.self_attn(
            normed,
            position_embeddings,
            attention_mask,
            cache,
            position_ids,
            valid,
            output_attentions=output_attentions,
        )
        if self.config.fp32_residual_connection:
            residual = residual + attention.float()
        else:
            residual = residual + attention
        normed = self.post_attention_layernorm(
            residual, out_dtype=activation_dtype
        )
        mlp_output = self.mlp(normed)
        if self.config.fp32_residual_connection:
            return residual + mlp_output.float()
        return residual + mlp_output


class Step5TextModel(NativePreTrainedModel):
    config_class = Step5TextConfig
    base_model_prefix = "model"
    _keep_in_fp32_modules_strict = [
        r"^(?:model\.)?layers\.\d+\.(?:input_layernorm|post_attention_layernorm)\.weight$",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "self_attn.indexer.q_norm.weight",
        "self_attn.indexer.k_norm.weight",
        "self_attn.indexer.k_norm.bias",
        "self_attn.indexer.w.weight",
        "final_layernorm.weight",
        "router.bias",
        "ssmax_s",
    ]
    _no_split_modules = ["Step5DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": Step5DecoderLayer,
        "attentions": Step5Attention,
    }

    @classmethod
    def _can_set_experts_implementation(cls):
        return False

    def __init__(self, config: Step5TextConfig):
        super().__init__(config)
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size
        )
        self.layers = nn.ModuleList(
            Step5DecoderLayer(config, index)
            for index in range(config.layers_hidden)
        )
        self.final_layernorm = Step5RMSNorm(
            config.hidden_size,
            config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )
        self.rotary_emb = Step5RotaryEmbedding(
            config, layer_types=list(config.rope_parameters)
        )
        self.gradient_checkpointing = False
        describe_text_model(self)
        self.post_init()

    def post_init(self) -> None:
        super().post_init()
        for index in range(
            self.config.layers_hidden,
            self.config.layers_hidden + self.config.nextn_predict_layers,
        ):
            self._keys_to_ignore_on_load_unexpected.add(
                rf"^model\.layers\.{index}\."
            )

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, Step5RMSNorm):
            init.zeros_(module.weight)
        elif isinstance(module, Step5Router):
            init.normal_(module.weight, std=self.config.initializer_range)
            init.zeros_(module.bias)
        elif isinstance(module, Step5Experts):
            for parameter in (module.gate, module.up, module.down):
                init.normal_(parameter, std=self.config.initializer_range)
        elif isinstance(module, Step5Attention) and module.sparse:
            init.zeros_(module.ssmax_s)

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Step5Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError(
                "Supply exactly one of input_ids and inputs_embeds"
            )
        embeddings = (
            self.token_embedding(input_ids)
            if inputs_embeds is None
            else inputs_embeds
        )
        if use_cache and cache is None:
            cache = Step5Cache(self.config)
        batch, length = embeddings.shape[:2]
        activation_dtype = embeddings.dtype
        seen = cache.get_seq_length() if cache is not None else 0
        total_length = seen + length
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape[0] != batch:
                raise ValueError("Step5 expects a 2D attention_mask matching the input batch")
            if attention_mask.shape[-1] < length:
                raise ValueError(
                    "attention_mask must cover at least the current query length"
                )
            attention_mask = attention_mask[:, -total_length:].to(
                device=embeddings.device, dtype=torch.bool
            )
            valid = attention_mask[:, attention_mask.shape[-1] - length:]
        else:
            valid = torch.ones(
                (batch, length), dtype=torch.bool, device=embeddings.device
            )

        if seen:
            # Recover any prefix omitted by a mask for the new tokens.
            if attention_mask is None:
                attention_mask = valid
            omitted = total_length - attention_mask.shape[-1]
            if omitted:
                previous_valid = cache.layers[0].valid[:, :omitted]
                attention_mask = torch.cat(
                    (previous_valid.to(embeddings.device), attention_mask), dim=-1
                )

        if position_ids is None:
            if attention_mask is None:
                position_ids = torch.arange(
                    seen, total_length, device=embeddings.device
                ).unsqueeze(0)
            else:
                positions = attention_mask.long().cumsum(dim=-1) - 1
                position_ids = positions.masked_fill(~attention_mask, 1)[:, seen:]
        elif position_ids.ndim == 1:
            position_ids = position_ids.unsqueeze(0)
        elif position_ids.ndim == 3:
            position_ids = position_ids[0]
        position_ids = position_ids.to(embeddings.device).expand(batch, length)

        full_mask = None
        sliding_mask = None
        full_layers = [
            index
            for index, kind in enumerate(
                self.config.layer_types[: self.config.layers_hidden]
            )
            if kind == "full_attention"
        ]
        sliding_layers = [
            index
            for index, kind in enumerate(
                self.config.layer_types[: self.config.layers_hidden]
            )
            if kind == "sliding_attention"
        ]
        if full_layers:
            full_mask = create_causal_mask(
                self.config,
                embeddings,
                attention_mask,
                cache,
                position_ids=position_ids,
                layer_idx=full_layers[0],
                allow_is_causal_skip=False,
            )
        if sliding_layers:
            sliding_mask = create_sliding_window_causal_mask(
                self.config,
                embeddings,
                attention_mask,
                cache,
                position_ids=position_ids,
                layer_idx=sliding_layers[0],
                allow_is_causal_skip=False,
            )

        position_cache = {}

        def embeddings_for(kind: str):
            if kind not in position_cache:
                position_cache[kind] = self.rotary_emb(
                    embeddings, position_ids, kind
                )
            return position_cache[kind]

        hidden_states = (
            embeddings.float()
            if self.config.fp32_residual_connection
            else embeddings
        )
        output_attentions = kwargs.get("output_attentions", self.config.output_attentions)
        for layer in self.layers:
            layer_type = self.config.layer_types[layer.layer_idx]
            mask = (
                full_mask
                if layer_type == "full_attention"
                else sliding_mask
            )
            hidden_states = layer(
                hidden_states,
                position_embeddings=embeddings_for(layer_type),
                attention_mask=mask,
                cache=cache,
                position_ids=position_ids,
                valid=valid,
                activation_dtype=activation_dtype,
                output_attentions=output_attentions,
            )
        last_hidden = self.final_layernorm(
            hidden_states, out_dtype=activation_dtype
        )
        return BaseModelOutputWithPast(
            last_hidden_state=last_hidden, cache=cache
        )


class _Step5CheckpointLoad:
    @staticmethod
    def _load_pretrained_model(
        model,
        state_dict,
        checkpoint_files,
        load_config,
        expected_keys=None,
    ):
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


class Step5ForCausalLM(
    _Step5CheckpointLoad, NativePreTrainedModel, GenerationMixin
):
    config_class = Step5TextConfig
    base_model_prefix = "model"
    _tied_weights_keys = {}

    @classmethod
    def _can_set_experts_implementation(cls):
        return False

    def __init__(self, config: Step5TextConfig):
        super().__init__(config)
        self.model = Step5TextModel(config)
        self.vocab_size = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        describe_text_model(self)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, Step5TextModel):
            return
        if isinstance(module, nn.Linear):
            init.normal_(module.weight, std=self.config.initializer_range)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, std=self.config.initializer_range)

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = inherit_module_node(self.model.token_embedding, value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = inherit_module_node(self.lm_head, value)

    def _prepare_cache_for_generation(
        self,
        generation_config,
        model_kwargs,
        generation_mode,
        batch_size,
        max_cache_length,
    ):
        if generation_config.use_cache and model_kwargs.get("cache") is None:
            model_kwargs["cache"] = Step5Cache(self.config)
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
        **kwargs,
    ):
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(
            slice_logits_to_keep(output.last_hidden_state, logits_to_keep)
        )
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.vocab_size
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )


def _vision_2d_rope(
    tensor: torch.Tensor,
    grid_h: int,
    grid_w: int,
    use_cls_token: bool,
) -> torch.Tensor:
    """Apply adjacent-pair 2D RoPE to a vision attention tensor."""

    head_dim = tensor.shape[-1]
    axis_dim = head_dim // 2
    if axis_dim % 2:
        raise ValueError("vision head dimension must be divisible by four")
    inv_freq = 1.0 / (
        10000.0
        ** (
            torch.arange(
                0,
                axis_dim,
                2,
                device=tensor.device,
                dtype=torch.float32,
            )
            / axis_dim
        )
    )
    rows = (
        torch.arange(grid_h, device=tensor.device, dtype=torch.float32)
        + (1.0 if use_cls_token else 0.0)
    ).view(-1, 1).expand(-1, grid_w).reshape(-1)
    columns = (
        torch.arange(grid_w, device=tensor.device, dtype=torch.float32)
        + (1.0 if use_cls_token else 0.0)
    ).view(1, -1).expand(grid_h, -1).reshape(-1)
    width_phase = (columns[:, None] * inv_freq[None, :]).repeat_interleave(
        2, dim=-1
    )
    height_phase = (rows[:, None] * inv_freq[None, :]).repeat_interleave(
        2, dim=-1
    )
    angles = torch.cat((width_phase, height_phase), dim=-1)
    if use_cls_token:
        angles = torch.cat(
            (
                torch.zeros(
                    (1, angles.shape[-1]),
                    dtype=angles.dtype,
                    device=angles.device,
                ),
                angles,
            ),
            dim=0,
        )
    cos = angles.cos().unsqueeze(0).unsqueeze(0)
    sin = angles.sin().unsqueeze(0).unsqueeze(0)
    values = tensor.float()
    return (values * cos + rotate_adjacent_pairs(values) * sin).to(
        tensor.dtype
    )


class Step5VisionAttention(nn.Module):
    def __init__(self, config: Step5VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.scaling = self.head_dim**-0.5
        self.fused_qkv = nn.Linear(
            self.hidden_size, 3 * self.hidden_size, bias=True
        )
        self.out = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_h: int,
        grid_w: int,
        use_cls_token: bool = False,
    ) -> torch.Tensor:
        batch, length, _ = hidden_states.shape
        q, k, v = self.fused_qkv(hidden_states).chunk(3, dim=-1)
        q = q.view(
            batch, length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = k.view(
            batch, length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        v = v.view(
            batch, length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        q = _vision_2d_rope(q, grid_h, grid_w, use_cls_token)
        k = _vision_2d_rope(k, grid_h, grid_w, use_cls_token)
        outputs = []
        chunk = 128
        for start in range(0, length, chunk):
            end = min(start + chunk, length)
            q_chunk = q[:, :, start:end]
            scores = (
                torch.matmul(q_chunk, k.transpose(-2, -1)) * self.scaling
            )
            probabilities = torch.softmax(
                scores.float(), dim=-1
            ).to(scores.dtype)
            outputs.append(torch.matmul(probabilities, v))
        context = torch.cat(outputs, dim=2)
        context = context.transpose(1, 2).reshape(
            batch, length, self.hidden_size
        )
        return self.out(context)


class Step5VisionMLP(nn.Module):
    def __init__(self, config: Step5VisionConfig):
        super().__init__()
        hidden = int(config.hidden_size * config.mlp_ratio)
        self.up = nn.Linear(config.hidden_size, hidden, bias=True)
        self.down = nn.Linear(hidden, config.hidden_size, bias=True)

    @staticmethod
    def _quick_gelu(values: torch.Tensor) -> torch.Tensor:
        return values * torch.sigmoid(1.702 * values)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down(self._quick_gelu(self.up(hidden_states)))


class Step5VisionBlock(GradientCheckpointingLayer):
    def __init__(self, config: Step5VisionConfig):
        super().__init__()
        self.config = config
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=1e-5)
        self.self_attn = Step5VisionAttention(config)
        self.layer_scale_1 = (
            Step5LayerScale(config.hidden_size, config.ls_init_value)
            if config.ls_init_value is not None
            else nn.Identity()
        )
        self.post_attention_layernorm = nn.LayerNorm(
            config.hidden_size, eps=1e-5
        )
        self.mlp = Step5VisionMLP(config)
        self.layer_scale_2 = (
            Step5LayerScale(config.hidden_size, config.ls_init_value)
            if config.ls_init_value is not None
            else nn.Identity()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_h: int,
        grid_w: int,
        use_cls_token: bool,
    ) -> torch.Tensor:
        attention = self.self_attn(
            self.input_layernorm(hidden_states),
            grid_h,
            grid_w,
            use_cls_token,
        )
        hidden_states = hidden_states + self.layer_scale_1(attention)
        return hidden_states + self.layer_scale_2(
            self.mlp(self.post_attention_layernorm(hidden_states))
        )


class Step5VisionModel(NativePreTrainedModel):
    config_class = Step5VisionConfig
    _no_split_modules = ["Step5VisionBlock"]

    def __init__(self, config: Step5VisionConfig):
        super().__init__(config)
        if config.hidden_act != "quick_gelu":
            raise ValueError(
                f"Unsupported Step5 vision activation {config.hidden_act!r}"
            )
        self.hidden_size = config.hidden_size
        self.patch_size = config.patch_size
        self.patch_embedding = nn.Conv2d(
            3,
            config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        self.patch_layernorm = (
            nn.LayerNorm(config.hidden_size, eps=1e-5)
            if config.use_patch_layernorm
            else nn.Identity()
        )
        self.final_layernorm = (
            nn.LayerNorm(config.hidden_size, eps=1e-5)
            if config.use_final_layernorm
            else nn.Identity()
        )
        self.layers = nn.ModuleList(
            Step5VisionBlock(config) for _ in range(config.layers_hidden)
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(config.hidden_size, config.hidden_size * 2, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(config.hidden_size * 2, config.hidden_size * 4, kernel_size=3, stride=2, padding=1),
        )
        if config.use_abs_posemb:
            self.position_embedding_grid_size = config.image_size // config.patch_size
            position_embedding_tokens = self.position_embedding_grid_size**2 + int(
                config.use_cls_token
            )
            self.position_embedding = nn.Parameter(
                torch.empty(
                    position_embedding_tokens,
                    config.hidden_size,
                )
            )
        else:
            self.position_embedding_grid_size = 0
            self.position_embedding = None
        self.class_embedding = (
            nn.Parameter(torch.empty(config.hidden_size))
            if config.use_cls_token
            else None
        )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, Step5VisionModel):
            if module.position_embedding is not None:
                init.normal_(
                    module.position_embedding,
                    std=module.hidden_size**-0.5,
                )
            if module.class_embedding is not None:
                init.normal_(
                    module.class_embedding,
                    std=module.hidden_size**-0.5,
                )
        elif isinstance(module, Step5LayerScale):
            init.constant_(module.gamma, self.config.ls_init_value)
        elif isinstance(module, nn.Linear):
            init.normal_(
                module.weight, std=self.config.initializer_range
            )
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            init.normal_(
                module.weight, std=self.config.initializer_range
            )
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            init.ones_(module.weight)
            init.zeros_(module.bias)

    def _sample_position_embedding(
        self, grid_h: int, grid_w: int
    ) -> torch.Tensor | None:
        if self.position_embedding is None:
            return None
        if (
            grid_h == self.position_embedding_grid_size
            and grid_w == self.position_embedding_grid_size
        ):
            return self.position_embedding.reshape(1, -1, self.hidden_size)
        positions = self.position_embedding
        cls_position = None
        if self.config.use_cls_token:
            cls_position = positions[:1]
            positions = positions[1:]
        positions = positions.reshape(
            1,
            self.position_embedding_grid_size,
            self.position_embedding_grid_size,
            self.hidden_size,
        ).permute(0, 3, 1, 2)
        positions = F.interpolate(
            positions.float(),
            size=(grid_h, grid_w),
            mode="bilinear",
            align_corners=False,
        ).to(self.position_embedding.dtype)
        positions = positions.permute(0, 2, 3, 1).reshape(
            1, grid_h * grid_w, self.hidden_size
        )
        if cls_position is not None:
            positions = torch.cat(
                (cls_position.reshape(1, 1, self.hidden_size), positions),
                dim=1,
            )
        return positions

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.ndim != 4:
            raise ValueError(
                "Step5 vision input must have shape [batch, 3, height, width]"
            )
        batch, channels, height, width = pixel_values.shape
        if channels != 3:
            raise ValueError(
                f"Step5 vision expects 3 input channels, got {channels}"
            )
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                "Step5 image height and width must be divisible by patch_size"
            )
        grid_h = height // self.patch_size
        grid_w = width // self.patch_size
        hidden_states = self.patch_embedding(pixel_values)
        hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(
            batch, grid_h * grid_w, self.hidden_size
        )
        if self.class_embedding is not None:
            class_token = self.class_embedding.view(
                1, 1, self.hidden_size
            ).expand(batch, -1, -1)
            hidden_states = torch.cat((class_token, hidden_states), dim=1)
        positions = self._sample_position_embedding(grid_h, grid_w)
        if positions is not None:
            hidden_states = hidden_states + positions.to(
                hidden_states.device, hidden_states.dtype
            )
        hidden_states = self.patch_layernorm(hidden_states)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, grid_h, grid_w, self.config.use_cls_token
            )
        hidden_states = self.final_layernorm(hidden_states)
        if self.class_embedding is not None:
            hidden_states = hidden_states[:, 1:, :]
        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch, self.hidden_size, grid_h, grid_w
        )
        hidden_states = self.downsample(hidden_states)
        return hidden_states.flatten(2).transpose(1, 2)


class Step5ForConditionalGeneration(
    _Step5CheckpointLoad, NativePreTrainedModel, GenerationMixin
):
    config_class = Step5Config
    _tied_weights_keys = {}
    _no_split_modules = [
        "Step5DecoderLayer",
        "Step5VisionBlock",
    ]

    @classmethod
    def _can_set_experts_implementation(cls):
        return False

    def __init__(self, config: Step5Config):
        super().__init__(config)
        self.model = Step5TextModel(config.text_config)
        self.vision_model = Step5VisionModel(config.vision_config)
        self.modality_projector = nn.Linear(
            config.vision_config.hidden_size * 4,
            config.text_config.hidden_size,
            bias=config.projector_bias,
        )
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab,
            bias=False,
        )
        describe_text_model(self, vision_backbone="vision_model")
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (Step5TextModel, Step5VisionModel)):
            return
        if isinstance(module, nn.Linear):
            init.normal_(
                module.weight, std=self.config.text_config.initializer_range
            )
            if module.bias is not None:
                init.zeros_(module.bias)

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = inherit_module_node(self.model.token_embedding, value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = inherit_module_node(self.lm_head, value)

    def _prepare_cache_for_generation(
        self,
        generation_config,
        model_kwargs,
        generation_mode,
        batch_size,
        max_cache_length,
    ):
        if generation_config.use_cache and model_kwargs.get("cache") is None:
            model_kwargs["cache"] = Step5Cache(self.config)
            return
        super()._prepare_cache_for_generation(
            generation_config,
            model_kwargs,
            generation_mode,
            batch_size,
            max_cache_length,
        )

    def _image_slots(self, input_ids, inputs_embeds):
        if inputs_embeds is None:
            return input_ids.eq(self.config.image_token_id)
        image_vector = self.model.token_embedding.weight[self.config.image_token_id]
        return inputs_embeds.eq(image_vector).all(dim=-1)

    def _expand_inputs_for_generation(
        self, expand_size=1, is_encoder_decoder=False, input_ids=None, **model_kwargs
    ):
        pixels = model_kwargs.pop("pixel_values", None)
        if pixels is not None and expand_size > 1:
            # Each row of the rectangular pixel batch produces the same number
            # of slots. Repeat whole prompt groups in the order of the text beams.
            slots = self._image_slots(input_ids, model_kwargs.get("inputs_embeds"))
            counts = slots.sum(dim=-1).tolist()
            if not len(pixels) or sum(counts) % len(pixels):
                raise ValueError("Image token count must match the image batch")
            width = sum(counts) // len(pixels)
            if not width or any(count % width for count in counts):
                raise ValueError("Each prompt must contain complete image token groups")
            groups = pixels.split([count // width for count in counts])
            pixels = torch.cat([group for group in groups for _ in range(expand_size)])
        input_ids, model_kwargs = super()._expand_inputs_for_generation(
            expand_size=expand_size, is_encoder_decoder=is_encoder_decoder,
            input_ids=input_ids, **model_kwargs,
        )
        if pixels is not None:
            model_kwargs["pixel_values"] = pixels
        return input_ids, model_kwargs

    def prepare_inputs_for_generation(
        self, input_ids, next_sequence_length=None, cache=None, attention_mask=None,
        inputs_embeds=None, is_first_iteration=False, **kwargs,
    ):
        result = super().prepare_inputs_for_generation(
            input_ids, next_sequence_length=next_sequence_length, cache=cache,
            attention_mask=attention_mask, inputs_embeds=inputs_embeds,
            is_first_iteration=is_first_iteration, **kwargs,
        )
        cache = result.get("cache")
        if cache is not None and cache.get_seq_length():
            result.pop("pixel_values", None)
        return result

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
        pixel_values=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError(
                "Supply exactly one of input_ids and inputs_embeds"
            )
        embeddings = (
            self.model.token_embedding(input_ids)
            if inputs_embeds is None
            else inputs_embeds
        )
        if pixel_values is not None:
            image_slots = self._image_slots(input_ids, inputs_embeds)
            vision_dtype = self.vision_model.patch_embedding.weight.dtype
            image_features = self.modality_projector(
                self.vision_model(pixel_values.to(dtype=vision_dtype))
            ).reshape(-1, self.config.text_config.hidden_size)
            image_features = image_features.to(
                device=embeddings.device, dtype=embeddings.dtype
            )
            image_count = int(image_slots.sum().item())
            if image_count != image_features.shape[0]:
                raise ValueError(
                    "image token count does not match projected image "
                    f"features: {image_count} != "
                    f"{image_features.shape[0]}"
                )
            embeddings = embeddings.masked_scatter(
                image_slots.unsqueeze(-1), image_features
            )
        output = self.model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=embeddings,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(
            slice_logits_to_keep(output.last_hidden_state, logits_to_keep)
        )
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=output.cache,
            hidden_states=output.hidden_states,
            attentions=output.attentions,
        )
