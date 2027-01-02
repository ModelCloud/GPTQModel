# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.cache_traits import MODEL_CACHE
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.expert_storage import ExpertStorageTraits
from gptqmodel_torch.llava import _ImageTokenDecoder
from gptqmodel_torch.model_nodes import (
    describe_multimodal_model,
    describe_text_model,
    inherit_module_node,
)
from gptqmodel_torch.nn import rms_norm_with_float32_gain
from gptqmodel_torch.norm import center_last, normalize_rms
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.auto import NativeModelBase
from ..rotary import PatternRotaryEmbedding
from ..runtime import (
    Cache,
    CacheLayerMixin,
    GenerationMixin,
    GradientCheckpointingLayer,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration_step5 import Step5Config, Step5TextConfig, Step5VisionConfig


class Step5CacheLayer(CacheLayerMixin):
    """Per-layer Step-5 state, including raw sparse-indexer keys and logits."""

    is_croppable = True
    is_sliding = False
    is_compileable = False

    def __init__(self):
        super().__init__()
        self.positions = None
        self.valid = None
        self.indexer_keys = None
        self.indexer_z = None

    def lazy_initialization(self, key_states, value_states):
        self.keys = torch.empty(
            (key_states.shape[0], 0, *key_states.shape[2:]),
            dtype=key_states.dtype,
            device=key_states.device,
        )
        self.values = torch.empty(
            (value_states.shape[0], 0, *value_states.shape[2:]),
            dtype=value_states.dtype,
            device=value_states.device,
        )
        self.is_initialized = True

    def update(self, key_states, value_states, cache_kwargs=None):
        cache_kwargs = cache_kwargs or {}
        positions = cache_kwargs["positions"]
        valid = cache_kwargs["valid"]
        indexer_keys = cache_kwargs.get("indexer_keys")
        indexer_z = cache_kwargs.get("indexer_z")
        if not self.is_initialized:
            self.keys = key_states
            self.values = value_states
            self.positions = positions
            self.valid = valid
            self.indexer_keys = indexer_keys
            self.indexer_z = indexer_z
            self.is_initialized = True
        else:
            self.keys = torch.cat((self.keys, key_states), dim=1)
            self.values = torch.cat((self.values, value_states), dim=1)
            self.positions = torch.cat((self.positions, positions), dim=1)
            self.valid = torch.cat((self.valid, valid), dim=1)
            if indexer_keys is not None:
                if self.indexer_keys is None:
                    self.indexer_keys = indexer_keys
                else:
                    self.indexer_keys = torch.cat((self.indexer_keys, indexer_keys), dim=1)
            if indexer_z is not None:
                if self.indexer_z is None:
                    self.indexer_z = indexer_z
                else:
                    self.indexer_z = torch.cat((self.indexer_z, indexer_z), dim=1)
        return self.keys, self.values

    def get_seq_length(self) -> int:
        if not self.is_initialized or self.positions is None:
            return 0
        return int(self.positions.shape[1])

    def get_max_length(self) -> int:
        return -1

    def get_mask_sizes(self, query_length: int):
        return self.get_seq_length() + query_length, 0

    def crop(self, tokens_to_remove: int) -> None:
        if tokens_to_remove > 0:
            raise ValueError("`crop` expects a non-positive token count")
        if tokens_to_remove == 0 or not self.is_initialized:
            return
        remove = -tokens_to_remove
        length = self.get_seq_length()
        if remove > length:
            raise ValueError("Cannot crop beyond the cached sequence length")
        keep = length - remove
        if keep == 0:
            self.reset()
            return
        self.keys = self.keys[:, :keep]
        self.values = self.values[:, :keep]
        self.positions = self.positions[:, :keep]
        self.valid = self.valid[:, :keep]
        if self.indexer_keys is not None:
            self.indexer_keys = self.indexer_keys[:, :keep]
        if self.indexer_z is not None:
            self.indexer_z = self.indexer_z[:, :keep]

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        if not self.is_initialized:
            return
        index = beam_idx.to(self.keys.device)
        self.keys = self.keys.index_select(0, index)
        self.values = self.values.index_select(0, index.to(self.values.device))
        self.positions = self.positions.index_select(0, index.to(self.positions.device))
        self.valid = self.valid.index_select(0, index.to(self.valid.device))
        if self.indexer_keys is not None:
            self.indexer_keys = self.indexer_keys.index_select(
                0, index.to(self.indexer_keys.device)
            )
        if self.indexer_z is not None:
            self.indexer_z = self.indexer_z.index_select(0, index.to(self.indexer_z.device))

    def batch_repeat_interleave(self, repeats: int) -> None:
        if not self.is_initialized:
            return
        self.keys = self.keys.repeat_interleave(repeats, dim=0)
        self.values = self.values.repeat_interleave(repeats, dim=0)
        self.positions = self.positions.repeat_interleave(repeats, dim=0)
        self.valid = self.valid.repeat_interleave(repeats, dim=0)
        if self.indexer_keys is not None:
            self.indexer_keys = self.indexer_keys.repeat_interleave(repeats, dim=0)
        if self.indexer_z is not None:
            self.indexer_z = self.indexer_z.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if not self.is_initialized:
            return
        self.keys = self.keys.index_select(0, indices.to(self.keys.device))
        self.values = self.values.index_select(0, indices.to(self.values.device))
        self.positions = self.positions.index_select(0, indices.to(self.positions.device))
        self.valid = self.valid.index_select(0, indices.to(self.valid.device))
        if self.indexer_keys is not None:
            self.indexer_keys = self.indexer_keys.index_select(
                0, indices.to(self.indexer_keys.device)
            )
        if self.indexer_z is not None:
            self.indexer_z = self.indexer_z.index_select(
                0, indices.to(self.indexer_z.device)
            )

    def reset(self) -> None:
        self.keys = self.values = None
        self.positions = self.valid = None
        self.indexer_keys = self.indexer_z = None
        self.is_initialized = False


class Step5Cache(Cache):
    """Caller-owned cache for Step-5 text and multimodal decoding."""
    supports_beam_reorder = True


    def __init__(self, config):
        if isinstance(config, Step5Config):
            text_config = config.text_config
        else:
            text_config = config
        self.config = text_config
        super().__init__(
            layers=[Step5CacheLayer() for _ in range(text_config.layers_hidden)]
        )

    def update(
        self,
        key_states,
        value_states,
        layer_idx,
        positions,
        valid,
        indexer_keys=None,
        indexer_z=None,
    ):
        return self.layers[layer_idx].update(
            key_states,
            value_states,
            {
                "positions": positions,
                "valid": valid,
                "indexer_keys": indexer_keys,
                "indexer_z": indexer_z,
            },
        )

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if not self.layers:
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_max_length(self) -> int:
        return -1

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0):
        return self.layers[layer_idx].get_mask_sizes(query_length)

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()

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


class Step5RMSNorm(nn.Module):
    initialize_unit_gain = True

    def __init__(self, dim: int, eps: float = 1e-5, zero_centered: bool = True):
        super().__init__()
        self.eps = eps
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(torch.empty(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gain = self.weight.float()
        if self.zero_centered:
            gain = 1.0 + gain
        return rms_norm_with_float32_gain(hidden_states, gain, self.eps)


class Step5LayerNorm(nn.Module):
    initialize_unit_gain = True

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim))
        self.bias = nn.Parameter(torch.empty(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = normalize_rms(center_last(hidden_states.float()), self.eps)
        return (normalized * self.weight.float() + self.bias.float()).to(hidden_states.dtype)


class Step5RotaryEmbedding(PatternRotaryEmbedding):
    """Pattern rotary embedding with the Step-5 even-width prefix rounding."""

    def compute_frequencies(self, kind, device=None):
        params = self.config.rope_parameters[kind]
        head_dim = params.get("head_dim") or self.config.head_dim
        factor = params.get("partial_rotary_factor", 1.0)
        width = 2 * math.floor(round(head_dim * factor) / 2)
        return _rope_inv_freq(width, params, device), 1.0


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_fp32(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    width = cos.shape[-1]
    values = x.float()
    cos_f = cos.float()
    sin_f = sin.float()
    rotated = values[..., :width] * cos_f + _rotate_half(values[..., :width]) * sin_f
    if width != values.shape[-1]:
        rotated = torch.cat((rotated, values[..., width:]), dim=-1)
    return rotated.to(x.dtype)


def _schedule_value(schedule, index: int, default=0.0):
    if isinstance(schedule, list):
        return schedule[index] if index < len(schedule) else default
    return schedule


def _swiglu(gate: torch.Tensor, up: torch.Tensor, limit, dtype: torch.dtype) -> torch.Tensor:
    gate_f = gate.float()
    up_f = up.float()
    gate_f = F.silu(gate_f)
    if limit is not None:
        gate_f = gate_f.clamp(max=limit)
        up_f = up_f.clamp(min=-limit, max=limit)
    return (gate_f * up_f).to(dtype)


class Step5MLP(nn.Module):
    def __init__(self, config, layer_idx: int, width: int | None = None, *, shared: bool = False):
        super().__init__()
        width = config.intermediate_size if width is None else width
        self.gate = nn.Linear(config.hidden_size, width, bias=False)
        self.up = nn.Linear(config.hidden_size, width, bias=False)
        self.down = nn.Linear(width, config.hidden_size, bias=False)
        schedule = config.swiglu_limits_shared if shared else config.swiglu_limits
        self.limit = _schedule_value(schedule, layer_idx, 7.0)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.gate(hidden_states)
        up = self.up(hidden_states)
        return self.down(_swiglu(gate, up, self.limit, hidden_states.dtype))


class Step5Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.moe_num_experts, config.hidden_size))
        self.bias = None
        if config.use_moe_router_bias:
            self.bias = nn.Parameter(torch.zeros(config.moe_num_experts), requires_grad=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states.float(), self.weight.float())


class Step5Experts(nn.Module):
    expert_storage = ExpertStorageTraits(accumulate_fp32=True)

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.num_experts = config.moe_num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
        )
        self.up = nn.Parameter(
            torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim)
        )
        self.down = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        self.limit = _schedule_value(config.swiglu_limits, layer_idx, 7.0)
        self.is_transposed = False
        self.has_gate = True
        self.has_bias = False
        self.is_concatenated = True
        self._is_expert_parallel = False

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return _swiglu(gate, up, self.limit, gate_up.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        original_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, self.hidden_dim)
        routed = torch.zeros(
            (flat.shape[0], self.hidden_dim), dtype=torch.float32, device=flat.device
        )
        for expert_idx in range(self.num_experts):
            tokens, slots = torch.where(top_k_index == expert_idx)
            if tokens.numel() == 0:
                continue
            selected = flat[tokens]
            gate = F.linear(selected, self.gate[expert_idx])
            up = F.linear(selected, self.up[expert_idx])
            activated = _swiglu(gate, up, self.limit, hidden_states.dtype)
            down = F.linear(activated, self.down[expert_idx]).float()
            # Each token can visit an expert at most once.
            routed[tokens] += down * top_k_weights[tokens, slots, None].float()
        return routed.to(hidden_states.dtype).reshape(original_shape)


class Step5MoEBlock(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.router = Step5Router(config)
        self.experts = Step5Experts(config, layer_idx)
        self.shared_experts = Step5MLP(
            config, layer_idx, width=config.share_expert_dim, shared=True
        )

    def _route(self, router_logits: torch.Tensor):
        config = self.config
        if config.moe_router_activation == "softmax":
            probabilities = torch.softmax(router_logits, dim=-1)
        else:
            probabilities = torch.sigmoid(router_logits)
        ranking = probabilities
        if self.router.bias is not None:
            ranking = ranking + self.router.bias.float().unsqueeze(0)
        order = torch.argsort(ranking, dim=-1, descending=True, stable=True)
        top_k_index = order[:, : config.moe_top_k]
        selected = probabilities.gather(-1, top_k_index)
        if config.norm_expert_weight:
            weights = selected / (selected.sum(dim=-1, keepdim=True) + 1e-20)
        else:
            weights = selected
        weights = weights * config.moe_router_scaling_factor
        return top_k_index, weights

    def forward(self, hidden_states: torch.Tensor):
        original_shape = hidden_states.shape
        flat = hidden_states.reshape(-1, original_shape[-1])
        router_logits = self.router(flat)
        top_k_index, top_k_weights = self._route(router_logits)
        routed = self.experts(flat, top_k_index, top_k_weights)
        shared = self.shared_experts(flat)
        output = (routed.float() + shared.float()).to(hidden_states.dtype)
        return output.reshape(original_shape), router_logits


def _attn_weights(scores, allowed):
    weights = torch.softmax(scores.masked_fill(~allowed, -1.0e30), dim=-1)
    return weights.masked_fill(~allowed, 0.0)


def _indexer_regions(indexer_keys, indexer_z, positions, valid, block_size):
    """Build a compact token table and summaries for complete regions."""

    tokens = valid.nonzero(as_tuple=True)[0]
    tokens = tokens[positions[tokens].argsort(stable=True)]
    region_ids, counts = torch.unique_consecutive(
        positions[tokens] // block_size, return_counts=True
    )
    starts = counts.cumsum(0) - counts
    offsets = torch.arange(max(block_size, int(counts.max())), device=tokens.device)
    indices = (starts[:, None] + offsets).clamp_max(tokens.numel() - 1)
    region_tokens = tokens[indices].masked_fill(offsets >= counts[:, None], -1)
    complete = (counts == block_size).nonzero(as_tuple=True)[0]
    complete_tokens = region_tokens[complete, :block_size]
    weights = indexer_z[complete_tokens].float().softmax(dim=1)
    means = (weights * indexer_keys[complete_tokens].float()).sum(dim=1)
    limit = torch.finfo(torch.float8_e4m3fn).max
    means = means.to(indexer_keys.dtype).float().clamp(-limit, limit)
    summaries = means.to(torch.float8_e4m3fn).float()
    return region_ids, region_tokens, complete, summaries


def _sparse_attn_row(
    q, k, v, indexer_q, indexer_w, indexer_k, indexer_z,
    query_positions, query_valid, key_positions, key_valid, sparse, scaling,
    output_attentions,
):
    """Gather the selected history and causal current region for each query group."""

    groups, heads_per_group, query_length, _ = q.shape
    key_length = k.shape[1]
    if not key_valid.any():
        weights = q.new_zeros((groups, heads_per_group, query_length, key_length)) if output_attentions else None
        return torch.zeros_like(q), weights

    block_size = sparse.region_block_size
    region_ids, region_tokens, complete, summaries = _indexer_regions(
        indexer_k, indexer_z, key_positions, key_valid, block_size
    )
    # Rotary positions can repeat or reset. A summary is causal only after
    # every token contributing to it has appeared in the input stream.
    region_ends = region_tokens[complete, :block_size].amax(dim=1)
    query_indices = torch.arange(key_length - query_length, key_length, device=q.device)
    indexer_heads = indexer_q.shape[1] // groups
    indexer_q = indexer_q.reshape(query_length, groups, indexer_heads, -1)
    indexer_w = indexer_w.reshape(query_length, groups, indexer_heads)
    group_index = torch.arange(groups, device=q.device)[:, None, None]
    contexts = []
    attn_weights = []
    # Limit the size of the gathered KV tiles and the query-by-region ranking.
    for start in range(0, query_length, 8):
        chunk = slice(start, start + 8)
        positions = query_positions[chunk]
        query_regions = positions // block_size
        eligible = (region_ids[complete] < query_regions[:, None]) & (
            region_ends < query_indices[chunk, None]
        )
        proxy_scores = torch.matmul(indexer_q[chunk].float(), summaries.T).relu()
        scores = (
            proxy_scores * (indexer_w[chunk].float() / math.sqrt(indexer_heads))[..., None]
        ).sum(dim=-2).transpose(0, 1)
        ranked = scores.masked_fill(~eligible, -torch.inf).argsort(dim=-1, descending=True, stable=True)
        ranked = ranked[..., :sparse.topk].sort(dim=-1, stable=True).values
        history = region_tokens[complete[ranked], :block_size]
        history = history.masked_fill(~eligible.expand_as(scores).gather(-1, ranked)[..., None], -1)
        history = history.flatten(-2)

        current_region = torch.searchsorted(region_ids, query_regions).clamp_max(region_ids.numel() - 1)
        current = region_tokens[current_region]
        current = current.masked_fill(
            (region_ids[current_region, None] != query_regions[:, None])
            | (current > query_indices[chunk, None])
            | (key_positions[current.clamp_min(0)] > positions[:, None]),
            -1,
        )
        token_ids = torch.cat((history, current.expand(groups, -1, -1)), dim=-1)
        allowed = (token_ids >= 0) & query_valid[chunk, None]
        token_ids = token_ids.clamp_min(0)
        keys = k[group_index, token_ids].float()
        values = v[group_index, token_ids].float()
        query = q[:, :, chunk].transpose(1, 2)
        weights = _attn_weights(
            torch.matmul(query, keys.transpose(-2, -1)) * scaling,
            allowed.unsqueeze(-2),
        )
        contexts.append(torch.matmul(weights, values).transpose(1, 2))
        if output_attentions:
            indices = token_ids.unsqueeze(-2).expand_as(weights)
            dense = weights.new_zeros((*weights.shape[:-1], key_length))
            attn_weights.append(dense.scatter_add_(-1, indices, weights).transpose(1, 2))

    context = torch.cat(contexts, dim=-2)
    return context, torch.cat(attn_weights, dim=-2) if output_attentions else None


def _rope_inv_freq(width: int, params: dict, device):
    theta = float(params["rope_theta"])
    indices = torch.arange(0, width, 2, dtype=torch.float32, device=device)
    inv = theta ** (-indices / width)
    if params.get("rope_type") == "llama3":
        factor = float(params.get("factor", 1.0))
        low = float(params.get("low_freq_factor", 1.0))
        high = float(params.get("high_freq_factor", 32.0))
        old = float(params.get("original_max_position_embeddings", 1))
        low_wavelen = old / low
        high_wavelen = old / high
        wavelen = 2 * math.pi / inv
        scaled = torch.where(wavelen > low_wavelen, inv / factor, inv)
        smooth = (old / wavelen - low) / (high - low)
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = ~(wavelen < high_wavelen) & ~(wavelen > low_wavelen)
        inv = torch.where(medium, smoothed, scaled)
    return inv


def _indexer_cos_sin(config, layer_type: str, position_ids, width: int, dtype):
    params = config.rope_parameters[layer_type]
    inv = _rope_inv_freq(width, params, position_ids.device)
    phase = position_ids.float().unsqueeze(-1) * inv
    angles = torch.cat((phase, phase), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


class Step5SparseIndexer(nn.Module):
    def __init__(self, config, layer_idx: int, layer_type: str):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        sparse = config.sparse_config
        self.num_heads = sparse.sparse_indexer_num_heads
        self.proxy_dim = sparse.proxy_dim
        self.rope_dim = sparse.sparse_indexer_rope_dim
        self.use_rope = sparse.sparse_indexer_use_rope
        self.q = nn.Linear(
            config.hidden_size, self.num_heads * self.proxy_dim, bias=False
        )
        self.k = nn.Linear(config.hidden_size, self.proxy_dim, bias=False)
        self.z = nn.Linear(config.hidden_size, self.proxy_dim, bias=False)
        self.w = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.q_norm = Step5RMSNorm(
            self.proxy_dim, eps=config.rms_norm_eps, zero_centered=config.zero_centered
        )
        self.k_norm = Step5LayerNorm(self.proxy_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor):
        batch, seq_len, _ = hidden_states.shape
        dtype = hidden_states.dtype
        q = self.q(hidden_states).view(
            batch, seq_len, self.num_heads, self.proxy_dim
        )
        k = self.k(hidden_states)
        z = self.z(hidden_states)
        w = F.linear(hidden_states, self.w.weight.to(dtype)).float()
        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.use_rope:
            cos, sin = _indexer_cos_sin(
                self.config, self.layer_type, position_ids, self.rope_dim, dtype
            )
            q = _apply_rotary_fp32(q, cos.unsqueeze(2), sin.unsqueeze(2))
            k = _apply_rotary_fp32(k, cos, sin)
        q_fp8 = q.to(torch.float8_e4m3fn).to(dtype)
        return q_fp8, k, z, w


class Step5Attn(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        geometry = config.attn_geometry(layer_idx)
        self.attn_heads = geometry["num_attention_heads"]
        self.kv_heads = geometry["num_attention_groups"]
        self.head_dim = geometry["head_dim"]
        self.kv_groups = self.attn_heads // self.kv_heads
        self.scaling = self.head_dim ** -0.5
        self.q = nn.Linear(
            config.hidden_size, self.attn_heads * self.head_dim, bias=False
        )
        self.k = nn.Linear(
            config.hidden_size, self.kv_heads * self.head_dim, bias=False
        )
        self.v = nn.Linear(
            config.hidden_size, self.kv_heads * self.head_dim, bias=False
        )
        self.out = nn.Linear(
            self.attn_heads * self.head_dim, config.hidden_size, bias=False
        )
        self.gate = None
        if config.use_head_wise_attn_gate:
            self.gate = nn.Linear(config.hidden_size, self.attn_heads, bias=False)
        self.q_norm = Step5RMSNorm(
            self.head_dim, eps=config.rms_norm_eps, zero_centered=config.zero_centered
        )
        self.k_norm = Step5RMSNorm(
            self.head_dim, eps=config.rms_norm_eps, zero_centered=config.zero_centered
        )
        sparse = config.sparse_config
        self.sparse_enabled = bool(
            sparse.enabled and self.layer_type in sparse.apply_to_layer_types
        )
        self.indexer = None
        self.ssmax_s = None
        if self.sparse_enabled:
            self.indexer = Step5SparseIndexer(config, layer_idx, self.layer_type)
            self.ssmax_s = nn.Parameter(
                torch.zeros(self.attn_heads), requires_grad=False
            )

    def _dense_attn(
        self, q, k, v, query_positions, query_valid, key_positions, key_valid, output_attentions,
    ):
        contexts = []
        attn_weights = []
        window = self.config.sliding_window if self.layer_type == "sliding_attention" else None
        key_length = k.shape[-2]
        key_indices = torch.arange(key_length, device=q.device)
        query_indices = key_indices[-q.shape[-2]:]
        for start in range(0, q.shape[-2], 128):
            chunk = slice(start, start + 128)
            positions = query_positions[:, chunk, None]
            allowed = (
                query_valid[:, chunk, None] & key_valid[:, None, :]
                & (key_indices <= query_indices[chunk, None])
                & (key_positions[:, None, :] <= positions)
            )
            keys, values = k, v
            if window is not None:
                allowed = allowed & (key_positions[:, None, :] > positions - window)
                # A sliding layer only needs keys in the union of the query windows.
                indices = allowed.any(dim=(0, 1)).nonzero(as_tuple=True)[0]
                keys = k.index_select(-2, indices)
                values = v.index_select(-2, indices)
                allowed = allowed.index_select(-1, indices)
            query = q[..., chunk, :]
            key_width = keys.shape[-2]
            weights = _attn_weights(
                torch.matmul(query.flatten(-3, -2), keys.float().transpose(-2, -1))
                .reshape(*query.shape[:-1], key_width) * self.scaling,
                allowed[:, None, None],
            )
            context = torch.matmul(weights.flatten(-3, -2), values.float()).reshape_as(query)
            contexts.append(context)
            if output_attentions:
                if window is not None:
                    dense = weights.new_zeros((*weights.shape[:-1], key_length))
                    weights = dense.index_copy_(-1, indices, weights)
                attn_weights.append(weights)
        return torch.cat(contexts, dim=-2), torch.cat(attn_weights, dim=-2) if output_attentions else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        valid: torch.Tensor,
        cache=None,
        position_embeddings=None,
        output_attentions: bool = False,
    ):
        batch, seq_len, _ = hidden_states.shape
        dtype = hidden_states.dtype
        q = self.q(hidden_states).view(
            batch, seq_len, self.attn_heads, self.head_dim
        )
        k = self.k(hidden_states).view(
            batch, seq_len, self.kv_heads, self.head_dim
        )
        v = self.v(hidden_states).view(
            batch, seq_len, self.kv_heads, self.head_dim
        )
        q = self.q_norm(q)
        k = self.k_norm(k)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q = _apply_rotary_fp32(q, cos.unsqueeze(2), sin.unsqueeze(2))
            k = _apply_rotary_fp32(k, cos.unsqueeze(2), sin.unsqueeze(2))
        if self.indexer is not None:
            indexer_q, indexer_k, indexer_z, indexer_w = self.indexer(
                hidden_states, position_ids
            )
        else:
            indexer_q = indexer_k = indexer_z = indexer_w = None

        if cache is not None:
            k_all, v_all = cache.update(
                k,
                v,
                self.layer_idx,
                position_ids,
                valid,
                indexer_keys=indexer_k,
                indexer_z=indexer_z,
            )
            layer_cache = cache.layers[self.layer_idx]
            key_positions = layer_cache.positions
            key_valid = layer_cache.valid
            if self.indexer is not None:
                indexer_k_all = layer_cache.indexer_keys
                indexer_z_all = layer_cache.indexer_z
            else:
                indexer_k_all = indexer_z_all = None
        else:
            k_all, v_all = k, v
            key_positions = position_ids
            key_valid = valid
            indexer_k_all, indexer_z_all = indexer_k, indexer_z

        q = q.transpose(1, 2).float().reshape(
            batch, self.kv_heads, self.kv_groups, seq_len, self.head_dim
        )
        k_all = k_all.transpose(1, 2)
        v_all = v_all.transpose(1, 2)
        if self.sparse_enabled and batch and seq_len:
            rows = [
                _sparse_attn_row(
                    q[row], k_all[row], v_all[row], indexer_q[row], indexer_w[row],
                    indexer_k_all[row], indexer_z_all[row], position_ids[row],
                    valid[row], key_positions[row], key_valid[row], self.config.sparse_config,
                    self.scaling, output_attentions,
                )
                for row in range(batch)
            ]
            context = torch.stack([row[0] for row in rows])
            weights = torch.stack([row[1] for row in rows]) if output_attentions else None
        elif batch and seq_len:
            context, weights = self._dense_attn(
                q, k_all, v_all, position_ids, valid, key_positions, key_valid, output_attentions,
            )
        else:
            context = q
            weights = q.new_zeros((*q.shape[:-1], k_all.shape[-2])) if output_attentions else None
        context = context.flatten(1, 2)
        if weights is not None:
            weights = weights.flatten(1, 2)
        if self.gate is not None:
            gate = torch.sigmoid(self.gate(hidden_states)).float()
            context = context * gate.transpose(1, 2).unsqueeze(-1)
        context = context.to(dtype).transpose(1, 2).reshape(batch, seq_len, self.attn_heads * self.head_dim)
        return self.out(context), weights


class Step5DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.input_layernorm = Step5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )
        self.self_attn = Step5Attn(config, layer_idx)
        self.post_attn_layernorm = Step5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )
        if layer_idx in config.moe_layers:
            self.mlp = Step5MoEBlock(config, layer_idx)
        else:
            self.mlp = Step5MLP(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        activation_dtype: torch.dtype,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_embeddings_by_type,
        cache=None,
        output_attentions: bool = False,
        **kwargs,
    ):
        del kwargs
        residual = hidden_states
        norm_input = residual.to(activation_dtype) if self.config.fp32_residual_connection else residual
        normed = self.input_layernorm(norm_input)
        attn_output, attn_weights = self.self_attn(
            normed,
            position_ids=position_ids,
            valid=attention_mask,
            cache=cache,
            position_embeddings=position_embeddings_by_type[self.layer_type],
            output_attentions=output_attentions,
        )
        if self.config.fp32_residual_connection:
            residual = residual + attn_output.float()
        else:
            residual = residual + attn_output

        norm_input = residual.to(activation_dtype) if self.config.fp32_residual_connection else residual
        normed = self.post_attn_layernorm(norm_input)
        if isinstance(self.mlp, Step5MoEBlock):
            mlp_output, router_logits = self.mlp(normed)
        else:
            mlp_output = self.mlp(normed)
            router_logits = None
        if self.config.fp32_residual_connection:
            residual = residual + mlp_output.float()
        else:
            residual = residual + mlp_output
        return residual, attn_weights, router_logits


_FP32_MODULE_PATTERNS = [
    "^model.final_layernorm.weight$",
    "^model.layers.*.input_layernorm.weight$",
    "^model.layers.*.post_attn_layernorm.weight$",
    "^model.layers.*.self_attn.q_norm.weight$",
    "^model.layers.*.self_attn.k_norm.weight$",
    "^model.layers.*.self_attn.indexer.q_norm.weight$",
    "^model.layers.*.self_attn.indexer.k_norm.weight$",
    "^model.layers.*.self_attn.indexer.k_norm.bias$",
    "^model.layers.[0-9]+.self_attn.indexer.w.weight$",
    "^model.layers.[0-9]+.self_attn.ssmax_s$",
    "^model.layers.[0-9]+.mlp.router.bias$",
]


def _init_text_module(module: nn.Module, std: float) -> None:
    if isinstance(module, Step5RMSNorm):
        if module.zero_centered:
            init.zeros_(module.weight)
        else:
            init.ones_(module.weight)
    elif isinstance(module, Step5LayerNorm):
        init.ones_(module.weight)
        init.zeros_(module.bias)
    elif isinstance(module, Step5Experts):
        for parameter in module.parameters(recurse=False):
            init.normal_(parameter, mean=0.0, std=std)
    elif isinstance(module, Step5Router):
        init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        if module.weight is not None:
            init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        init.normal_(module.weight, mean=0.0, std=std)
        if module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()


class Step5Model(NativeModelBase):
    config_class = Step5TextConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Step5DecoderLayer"]
    strict_fp32_patterns = _FP32_MODULE_PATTERNS
    _can_record_outputs = {
        "hidden_states": OutputRecorder(
            target_class=Step5DecoderLayer,
            index=0,
            capture_initial_hidden_state=True,
        ),
        "attentions": OutputRecorder(
            target_class=Step5DecoderLayer,
            index=1,
            capture_initial_hidden_state=False,
        ),
        "router_logits": OutputRecorder(
            target_class=Step5DecoderLayer,
            index=2,
            capture_initial_hidden_state=False,
        ),
    }

    def __init__(self, config: Step5TextConfig):
        super().__init__(config)
        self.gradient_checkpointing = False
        if len(config.layer_types) < config.layers_hidden:
            raise ValueError("`layer_types` is shorter than the backbone layer count")
        if (
            "sliding_attention" in config.layer_types[: config.layers_hidden]
            and (config.sliding_window is None or config.sliding_window <= 0)
        ):
            raise ValueError("Sliding attention layers require a positive `sliding_window`")
        self.token_embedding = nn.Embedding(
            config.vocab, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [Step5DecoderLayer(config, index) for index in range(config.layers_hidden)]
        )
        self.final_layernorm = Step5RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            zero_centered=config.zero_centered,
        )
        self.rotary_emb = Step5RotaryEmbedding(config)
        describe_text_model(self)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        _init_text_module(module, float(self.config.initializer_range or 0.02))

    def _prepare_positions(self, batch, seq_len, device, position_ids, attention_mask, cache):
        past_length = cache.get_seq_length() if cache is not None else 0
        prefix_valid = None
        if past_length > 0:
            first = cache.layers[0]
            if first.is_initialized and first.valid is not None:
                prefix_valid = first.valid.to(device=device, dtype=torch.bool)
        new_valid = None
        if attention_mask is not None:
            if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
                raise ValueError("`attention_mask` must be a 2D tensor or None")
            if attention_mask.shape[0] != batch:
                raise ValueError("`attention_mask` batch size does not match input")
            width = attention_mask.shape[1]
            if width == past_length + seq_len:
                new_valid = attention_mask[:, past_length:].to(device=device, dtype=torch.bool)
            elif width == seq_len:
                new_valid = attention_mask.to(device=device, dtype=torch.bool)
            else:
                raise ValueError(
                    f"`attention_mask` length must be {seq_len} or {past_length + seq_len}, got {width}"
                )
        if new_valid is None:
            new_valid = torch.ones((batch, seq_len), dtype=torch.bool, device=device)
        if position_ids is not None:
            if isinstance(position_ids, torch.Tensor) and position_ids.ndim == 1:
                position_ids = position_ids.unsqueeze(0)
            if not isinstance(position_ids, torch.Tensor) or position_ids.ndim != 2:
                raise ValueError("`position_ids` must be a 1D or 2D tensor")
            if position_ids.shape[0] not in (1, batch) or position_ids.shape[1] != seq_len:
                raise ValueError(
                    f"`position_ids` must have shape [1, {seq_len}] or [{batch}, {seq_len}]"
                )
            positions = position_ids.to(device=device, dtype=torch.long)
            if positions.shape[0] == 1 and batch != 1:
                positions = positions.expand(batch, -1)
        else:
            if attention_mask is not None:
                if prefix_valid is not None:
                    prefix_count = prefix_valid.sum(dim=-1)
                else:
                    prefix_count = torch.zeros((batch,), dtype=torch.long, device=device)
                counts = prefix_count.unsqueeze(-1) + new_valid.long().cumsum(dim=-1) - 1
                positions = torch.where(new_valid, counts, torch.ones_like(counts))
            else:
                if prefix_valid is not None:
                    base = prefix_valid.sum(dim=-1)
                else:
                    base = torch.full((batch,), past_length, dtype=torch.long, device=device)
                positions = base.unsqueeze(-1) + torch.arange(
                    seq_len, dtype=torch.long, device=device
                ).unsqueeze(0)
        if prefix_valid is not None and prefix_valid.shape[0] != batch:
            raise ValueError("Cache batch size does not match the current input batch")
        return positions, new_valid

    @capture_outputs
    @merge_with_config_defaults
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        cache=None,
        use_cache=None,
        output_hidden_states=None,
        output_attentions=None,
        output_router_logits=None,
        return_dict=None,
        **kwargs,
    ):
        del return_dict, kwargs
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of `input_ids` or `inputs_embeds`")
        if input_ids is not None:
            if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
                raise ValueError("`input_ids` must have shape [batch, sequence]")
            if input_ids.is_floating_point() or input_ids.dtype == torch.bool:
                raise ValueError("`input_ids` must be an integer tensor")
            batch, seq_len = input_ids.shape
            hidden_states = self.token_embedding(input_ids)
        else:
            if not isinstance(inputs_embeds, torch.Tensor) or inputs_embeds.ndim != 3:
                raise ValueError("`inputs_embeds` must have shape [batch, sequence, hidden]")
            if inputs_embeds.shape[-1] != self.config.hidden_size:
                raise ValueError("`inputs_embeds` hidden dimension does not match the model")
            batch, seq_len, _ = inputs_embeds.shape
            hidden_states = inputs_embeds
        device = hidden_states.device
        activation_dtype = hidden_states.dtype

        if use_cache is None:
            use_cache = bool(self.config.use_cache)
        if cache is None and use_cache:
            cache = Step5Cache(self.config)
        if cache is not None and not isinstance(cache, Step5Cache):
            raise ValueError("Step-5 requires a `Step5Cache` instance")

        positions, new_valid = self._prepare_positions(
            batch, seq_len, device, position_ids, attention_mask, cache
        )
        residual = (
            hidden_states.float()
            if self.config.fp32_residual_connection
            else hidden_states
        )
        layer_types = self.config.layer_types[: self.config.layers_hidden]
        position_embeddings_by_type = {
            kind: self.rotary_emb(hidden_states, positions, kind)
            for kind in dict.fromkeys(layer_types)
        }
        for layer in self.layers:
            residual, _, _ = layer(
                residual,
                activation_dtype=activation_dtype,
                position_ids=positions,
                attention_mask=new_valid,
                cache=cache,
                position_embeddings_by_type=position_embeddings_by_type,
                output_attentions=bool(output_attentions) if output_attentions is not None else False,
            )
        final_hidden = residual.to(activation_dtype) if self.config.fp32_residual_connection else residual
        last_hidden_state = self.final_layernorm(final_hidden)
        return MoeModelOutputWithPast(
            last_hidden_state=last_hidden_state,
            cache=cache if use_cache else None,
        )


def _select_logits_positions(tensor: torch.Tensor, logits_to_keep):
    if logits_to_keep is None:
        return tensor
    if isinstance(logits_to_keep, bool):
        raise ValueError("`logits_to_keep` must be an integer, tensor, or zero")
    if isinstance(logits_to_keep, int):
        if logits_to_keep == 0:
            return tensor
        if logits_to_keep < 0:
            raise ValueError("`logits_to_keep` must be nonnegative")
        return tensor[:, -logits_to_keep:, :]
    if isinstance(logits_to_keep, torch.Tensor):
        return slice_logits_to_keep(tensor, logits_to_keep)
    raise ValueError("`logits_to_keep` must be zero, an integer, or a tensor")


class Step5ForCausalLM(NativeModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    cache_traits = MODEL_CACHE
    text_traits = PAGED_TEXT
    config_class = Step5TextConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Step5DecoderLayer"]
    strict_fp32_patterns = _FP32_MODULE_PATTERNS

    def __init__(self, config: Step5TextConfig):
        super().__init__(config)
        self.gradient_checkpointing = False
        self.model = Step5Model(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        describe_text_model(self)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        _init_text_module(module, float(self.config.initializer_range or 0.02))

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = inherit_module_node(
            self.model.token_embedding, value
        )

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = inherit_module_node(self.lm_head, new_embeddings)

    def _prepare_cache_for_generation(
        self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
    ):
        super()._prepare_cache_for_generation(
            generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
        )
        if generation_config.use_cache is False or model_kwargs.get("cache") is not None:
            return
        model_kwargs["cache"] = Step5Cache(self.config)

    @can_return_tuple
    @merge_with_config_defaults
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        cache=None,
        output_attentions=None,
        output_hidden_states=None,
        output_router_logits=None,
        logits_to_keep=0,
        return_dict=None,
        **kwargs,
    ):
        config = self.config
        if output_attentions is None:
            output_attentions = bool(config.output_attentions)
        if output_hidden_states is None:
            output_hidden_states = bool(config.output_hidden_states)
        if output_router_logits is None:
            output_router_logits = bool(config.output_router_logits)
        model_output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
            **kwargs,
        )
        hidden_states = model_output.last_hidden_state
        loss = None
        if labels is None:
            selected = _select_logits_positions(hidden_states, logits_to_keep)
            logits = self.lm_head(selected).float()
        else:
            full_logits = self.lm_head(hidden_states).float()
            loss = self.loss_function(logits=full_logits, labels=labels, vocab_size=config.vocab, **kwargs)
            logits = _select_logits_positions(full_logits, logits_to_keep)
        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=model_output.cache,
            hidden_states=model_output.hidden_states,
            attentions=model_output.attentions,
            router_logits=model_output.router_logits,
        )


class Step5LayerScale(nn.Module):
    def __init__(self, width: int, init_value: float):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((width,), float(init_value)))


class Step5VisionAttn(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.width = width
        self.attn_heads = heads
        self.head_dim = width // heads
        self.fused_qkv = nn.Linear(width, 3 * width, bias=True)
        self.out = nn.Linear(width, width, bias=True)


class Step5VisionMLP(nn.Module):
    def __init__(self, width: int, up_width: int):
        super().__init__()
        self.up = nn.Linear(width, up_width, bias=True)
        self.down = nn.Linear(up_width, width, bias=True)


class Step5VisionBlock(nn.Module):
    def __init__(self, config: Step5VisionConfig):
        super().__init__()
        width = config.width
        self.input_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.self_attn = Step5VisionAttn(width, config.heads)
        self.post_attn_layernorm = nn.LayerNorm(
            width, eps=config.layer_norm_eps
        )
        up_width = int(math.floor(width * config.mlp_ratio))
        self.mlp = Step5VisionMLP(width, up_width)
        self.layer_scale_1 = None
        self.layer_scale_2 = None
        if config.ls_init_value is not None:
            self.layer_scale_1 = Step5LayerScale(width, config.ls_init_value)
            self.layer_scale_2 = Step5LayerScale(width, config.ls_init_value)

    def forward(self, hidden_states, grid_h, grid_w, has_cls, config):
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        batch, tokens, width = normed.shape
        heads = self.self_attn.attn_heads
        head_dim = self.self_attn.head_dim
        qkv = self.self_attn.fused_qkv(normed)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch, tokens, heads, head_dim).transpose(1, 2)
        k = k.view(batch, tokens, heads, head_dim).transpose(1, 2)
        v = v.view(batch, tokens, heads, head_dim).transpose(1, 2)
        if config.use_rope2d:
            q = self._rope2d(q, grid_h, grid_w, has_cls, config, head_dim)
            k = self._rope2d(k, grid_h, grid_w, has_cls, config, head_dim)
        q = q.to(hidden_states.dtype)
        k = k.to(hidden_states.dtype)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(weights, v).to(hidden_states.dtype)
        context = context.transpose(1, 2).reshape(batch, tokens, width)
        attn_output = self.self_attn.out(context)
        if self.layer_scale_1 is not None:
            attn_output = attn_output * self.layer_scale_1.gamma
        hidden_states = residual + attn_output

        residual = hidden_states
        normed = self.post_attn_layernorm(hidden_states)
        up = self.mlp.up(normed)
        activated = up * torch.sigmoid(1.702 * up)
        mlp_output = self.mlp.down(activated)
        if self.layer_scale_2 is not None:
            mlp_output = mlp_output * self.layer_scale_2.gamma
        return residual + mlp_output

    @staticmethod
    def _rope2d(x, grid_h, grid_w, has_cls, config, head_dim):
        half = head_dim // 2
        theta = float(config.rope_theta) * (
            float(config.rope_theta_rescale_factor) ** (head_dim / (head_dim - 2))
        )
        j = torch.arange(0, half // 2, dtype=torch.float32, device=x.device)
        freqs = theta ** (-2.0 * j / half)
        freqs = freqs.repeat_interleave(2)
        offset = 1 if has_cls else 0
        ys = torch.arange(grid_h, device=x.device) + offset
        xs = torch.arange(grid_w, device=x.device) + offset
        h_coords = ys.repeat_interleave(grid_w).float()
        w_coords = xs.repeat(grid_h).float()
        phase_w = w_coords[:, None] * freqs[None, :]
        phase_h = h_coords[:, None] * freqs[None, :]
        phases = torch.cat((phase_w, phase_h), dim=-1)
        if has_cls:
            phases = torch.cat(
                (torch.zeros((1, head_dim), dtype=torch.float32, device=x.device), phases),
                dim=0,
            )
        cos = phases.cos()[None, None, :, :]
        sin = phases.sin()[None, None, :, :]
        even, odd = x[..., 0::2], x[..., 1::2]
        c = cos[..., 0::2]
        s = sin[..., 0::2]
        out = torch.stack((even * c - odd * s, even * s + odd * c), dim=-1)
        return out.flatten(-2)


class Step5VisionModel(nn.Module):
    def __init__(self, config: Step5VisionConfig):
        super().__init__()
        self.config = config
        width = config.width
        self.patch_embedding = nn.Conv2d(
            config.num_channels,
            width,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=False,
        )
        if config.use_cls_token:
            self.class_embedding = nn.Parameter(torch.empty(width))
        else:
            self.class_embedding = None
        base = config.image_size // config.patch_size
        if config.use_abs_posemb:
            rows = base * base + (1 if config.use_cls_token else 0)
            self.position_embedding = nn.Parameter(torch.empty(rows, width))
        else:
            self.position_embedding = None
        if config.use_ln_pre:
            self.patch_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        else:
            self.patch_layernorm = None
        if config.use_ln_post:
            self.final_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        else:
            self.final_layernorm = None
        self.layers = nn.ModuleList(
            [Step5VisionBlock(config) for _ in range(config.layers)]
        )
        self.downsample = nn.ModuleList(
            [
                nn.Conv2d(width, 2 * width, 3, stride=2, padding=1, bias=True),
                nn.Conv2d(2 * width, 4 * width, 3, stride=2, padding=1, bias=True),
            ]
        )

    def _validate_pixels(self, pixel_values):
        if not isinstance(pixel_values, torch.Tensor):
            raise ValueError("`pixel_values` must be a tensor")
        if pixel_values.ndim < 3:
            raise ValueError("Pixel input must have at least [C, H, W] dimensions")
        leading = pixel_values.shape[:-3]
        if any(dim == 0 for dim in leading):
            raise ValueError("Pixel input leading dimensions must be nonempty")
        channels, height, width = pixel_values.shape[-3:]
        if channels != self.config.num_channels:
            raise ValueError(
                f"Pixel input channels must be {self.config.num_channels}, got {channels}"
            )
        patch = self.config.patch_size
        if height <= 0 or width <= 0 or height % patch or width % patch:
            raise ValueError("Pixel height and width must be positive multiples of patch_size")
        grid_h, grid_w = height // patch, width // patch
        base = self.config.image_size // patch
        if self.config.use_rope2d and (grid_h > base or grid_w > base):
            raise ValueError("Patch grid exceeds the configured image grid")
        return grid_h, grid_w

    def forward(self, pixel_values: torch.Tensor):
        grid_h, grid_w = self._validate_pixels(pixel_values)
        dtype = self.patch_embedding.weight.dtype
        pixels = pixel_values.to(dtype)
        pixels = pixels.reshape(-1, *pixels.shape[-3:])
        batch = pixels.shape[0]
        conv = self.patch_embedding(pixels)
        tokens = conv.flatten(2).transpose(1, 2)
        has_cls = self.config.use_cls_token
        if has_cls:
            cls = self.class_embedding.view(1, 1, -1).expand(batch, -1, -1)
            tokens = torch.cat((cls, tokens), dim=1)
        if self.position_embedding is not None:
            base = self.config.image_size // self.config.patch_size
            base_tokens = base * base
            position = self.position_embedding
            if has_cls:
                cls_pos = position[0:1].unsqueeze(0)
                spatial_pos = position[1 : base_tokens + 1]
            else:
                cls_pos = None
                spatial_pos = position[:base_tokens]
            if grid_h == base and grid_w == base:
                spatial = spatial_pos.unsqueeze(0)
            else:
                grid = (
                    spatial_pos.view(base, base, -1)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                )
                interp = F.interpolate(
                    grid.float(),
                    size=(grid_h, grid_w),
                    mode="bilinear",
                    align_corners=False,
                ).to(dtype)
                spatial = (
                    interp.squeeze(0)
                    .permute(1, 2, 0)
                    .reshape(-1, self.config.width)
                )
                spatial = spatial.unsqueeze(0)
            if has_cls:
                spatial = torch.cat((cls_pos, spatial), dim=1)
            tokens = tokens + spatial
        if self.patch_layernorm is not None:
            tokens = self.patch_layernorm(tokens)
        for block in self.layers:
            tokens = block(tokens, grid_h, grid_w, has_cls, self.config)
        if self.final_layernorm is not None:
            tokens = self.final_layernorm(tokens)
        if has_cls:
            tokens = tokens[:, 1:, :]
        features = (
            tokens.view(batch, grid_h, grid_w, self.config.width)
            .permute(0, 3, 1, 2)
        )
        for conv_layer in self.downsample:
            features = conv_layer(features)
        features = features.flatten(2).transpose(1, 2)
        return features


def _init_vision_module(module: nn.Module, config: Step5VisionConfig) -> None:
    if isinstance(module, Step5LayerScale):
        init.constant_(module.gamma, float(config.ls_init_value or 0.0))
    elif isinstance(module, nn.LayerNorm):
        init.ones_(module.weight)
        init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            init.zeros_(module.bias)
    elif isinstance(module, nn.Conv2d):
        init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            init.zeros_(module.bias)
    elif isinstance(module, nn.Parameter):
        return
    elif isinstance(module, Step5VisionModel):
        if module.class_embedding is not None:
            init.normal_(module.class_embedding, mean=0.0, std=0.02)
        if module.position_embedding is not None:
            init.normal_(module.position_embedding, mean=0.0, std=0.02)


class Step5ForConditionalGeneration(NativeModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    cache_traits = MODEL_CACHE
    text_traits = PAGED_TEXT
    config_class = Step5Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Step5DecoderLayer"]
    strict_fp32_patterns = _FP32_MODULE_PATTERNS

    def __init__(self, config: Step5Config):
        super().__init__(config)
        self.gradient_checkpointing = False
        self.model = Step5Model(config.text_config)
        self.vision_model = Step5VisionModel(config.vision_config)
        vision_width = config.vision_config.width
        self.modality_projector = nn.Linear(
            4 * vision_width,
            config.text_config.hidden_size,
            bias=config.projector_bias,
        )
        self.lm_head = nn.Linear(
            config.text_config.hidden_size,
            config.text_config.vocab,
            bias=False,
        )
        describe_multimodal_model(
            self,
            tower_paths={
                "model": "text",
                "vision_model": "vision",
                "modality_projector": "modality",
            },
        )
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(
            module,
            (
                Step5VisionBlock,
                Step5VisionAttn,
                Step5VisionMLP,
                Step5VisionModel,
                Step5LayerScale,
                nn.LayerNorm,
                nn.Conv2d,
            ),
        ):
            _init_vision_module(module, self.config.vision_config)
            return
        _init_text_module(module, float(self.config.text_config.initializer_range or 0.02))

    def get_input_embeddings(self):
        return self.model.token_embedding

    def set_input_embeddings(self, value):
        self.model.token_embedding = inherit_module_node(
            self.model.token_embedding, value
        )

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = inherit_module_node(self.lm_head, new_embeddings)

    @staticmethod
    def _flatten_images(pixel_values, label: str):
        if not isinstance(pixel_values, torch.Tensor):
            raise ValueError(f"`{label}` must be a tensor")
        if pixel_values.ndim < 3:
            raise ValueError(f"`{label}` must have at least [C, H, W] dimensions")
        leading = pixel_values.shape[:-3]
        if any(dim == 0 for dim in leading):
            raise ValueError(f"`{label}` leading dimensions must be nonempty")
        return pixel_values.reshape(-1, *pixel_values.shape[-3:])

    def _parse_num_patches(self, num_patches, overview_count: int, crop_count: int):
        if num_patches is None:
            values = [0] * overview_count
        elif isinstance(num_patches, torch.Tensor):
            if (
                num_patches.ndim != 1
                or num_patches.dtype == torch.bool
                or num_patches.is_floating_point()
                or num_patches.is_complex()
            ):
                raise ValueError("`num_patches` must be a 1D integer tensor")
            values = num_patches.tolist()
        elif isinstance(num_patches, (list, tuple)):
            values = list(num_patches)
        else:
            raise ValueError("`num_patches` must be a list, tuple, or integer tensor")
        if len(values) != overview_count:
            raise ValueError(
                f"`num_patches` must have {overview_count} entries, got {len(values)}"
            )
        normalized = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("`num_patches` entries must be nonnegative integers")
            normalized.append(value)
        if sum(normalized) != crop_count:
            raise ValueError(
                f"`num_patches` sum must equal crop count {crop_count}, got {sum(normalized)}"
            )
        return normalized

    def _project_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        features = self.vision_model(pixel_values)
        return self.modality_projector(features)

    def get_multimodal_embeddings(
        self,
        *,
        pixel_values=None,
        patch_pixel_values=None,
        num_patches=None,
        image_embeds=None,
        slots=None,
    ):
        text_hidden = self.config.text_config.hidden_size
        pixel_inputs = (
            pixel_values is not None
            or patch_pixel_values is not None
            or num_patches is not None
        )
        if image_embeds is not None:
            if pixel_inputs:
                raise ValueError("`image_embeds` cannot be combined with pixel inputs")
            if not isinstance(image_embeds, torch.Tensor) or image_embeds.ndim < 2:
                raise ValueError("`image_embeds` must have at least two dimensions")
            if image_embeds.shape[-1] != text_hidden:
                raise ValueError("`image_embeds` last dimension must match text hidden size")
            return image_embeds.reshape(-1, text_hidden)
        if pixel_values is None:
            if patch_pixel_values is not None:
                raise ValueError("`patch_pixel_values` requires `pixel_values`")
            return None
        overviews = self._flatten_images(pixel_values, "pixel_values")
        if patch_pixel_values is not None:
            crops = self._flatten_images(patch_pixel_values, "patch_pixel_values")
        else:
            crops = None
        crop_count = 0 if crops is None else crops.shape[0]
        counts = self._parse_num_patches(
            num_patches, overviews.shape[0], crop_count
        )
        overview_features = self._project_vision(overviews)
        crop_features = None if crops is None else self._project_vision(crops)
        if slots is not None and slots.size(0) > 1:
            overview = overview_features.size(1)
            crop = crop_features.size(1) if crop_features is not None else 0
            _ImageTokenDecoder.validate_media_groups(
                slots, (overview + count * crop for count in counts),
                "Each prompt must contain complete image groups including crops",
            )
        groups = []
        crop_offset = 0
        for index, count in enumerate(counts):
            if count:
                group = crop_features[crop_offset : crop_offset + count]
                groups.append(group.reshape(-1, text_hidden))
                crop_offset += count
            groups.append(overview_features[index])
        if crop_offset != crop_count:
            raise ValueError("Crop grouping does not cover all crop images")
        return torch.cat(groups, dim=0)

    def _partition_overviews(self, num_patches, placeholder_counts):
        overview_count = len(num_patches)
        prefix = [0]
        for count in num_patches:
            prefix.append(prefix[-1] + count)
        image_len = self.config.image_token_len
        patch_len = self.config.patch_token_len

        def search(prompt_index, used, chosen):
            if prompt_index == len(placeholder_counts):
                return chosen if used == overview_count else None
            for count in range(overview_count - used + 1):
                crops = prefix[used + count] - prefix[used]
                expected = count * image_len + crops * patch_len
                if expected == placeholder_counts[prompt_index]:
                    found = search(
                        prompt_index + 1, used + count, chosen + [count]
                    )
                    if found is not None:
                        return found
            return None

        partition = search(0, 0, [])
        if partition is None:
            raise ValueError("Image inputs do not match placeholder counts per prompt")
        return partition

    def _image_slots(self, input_ids, inputs_embeds):
        image_token_id = self.config.image_token_id
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Image inputs require `input_ids` or `inputs_embeds`")
            return input_ids == image_token_id
        if image_token_id >= self.config.text_config.vocab:
            raise ValueError("Image placeholders outside the vocabulary require `input_ids`")
        marker_id = torch.tensor([image_token_id], device=inputs_embeds.device)
        marker = self.get_input_embeddings()(marker_id)[0].to(inputs_embeds)
        return (inputs_embeds == marker).all(dim=-1)

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids=None,
        **model_kwargs,
    ):
        if expand_size == 1:
            return input_ids, model_kwargs
        original_ids = input_ids
        original_embeds = model_kwargs.get("inputs_embeds")
        media_keys = (
            "pixel_values",
            "patch_pixel_values",
            "num_patches",
            "image_embeds",
        )
        media = {
            key: model_kwargs.pop(key)
            for key in media_keys
            if key in model_kwargs
        }
        input_ids, model_kwargs = super()._expand_inputs_for_generation(
            expand_size=expand_size,
            is_encoder_decoder=is_encoder_decoder,
            input_ids=input_ids,
            **model_kwargs,
        )
        if not any(value is not None for value in media.values()):
            return input_ids, model_kwargs
        placeholder_counts = self._image_slots(original_ids, original_embeds).sum(dim=1).tolist()
        pixel_values = media.get("pixel_values")
        patch_values = media.get("patch_pixel_values")
        num_patches = media.get("num_patches")
        if pixel_values is not None:
            if not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim < 3:
                raise ValueError("`pixel_values` must be a tensor with image dimensions")
            overviews = pixel_values.reshape(-1, *pixel_values.shape[-3:])
            if patch_values is not None:
                if not isinstance(patch_values, torch.Tensor) or patch_values.ndim < 3:
                    raise ValueError(
                        "`patch_pixel_values` must be a tensor with image dimensions"
                    )
                crops = patch_values.reshape(-1, *patch_values.shape[-3:])
            else:
                crops = None
            crop_count = 0 if crops is None else crops.shape[0]
            counts = self._parse_num_patches(
                num_patches, overviews.shape[0], crop_count
            )
            partition = self._partition_overviews(counts, placeholder_counts)
            prefix = [0]
            for count in counts:
                prefix.append(prefix[-1] + count)
            expanded_overviews = []
            expanded_crops = []
            expanded_counts = []
            overview_start = 0
            for prompt_index, count in enumerate(partition):
                overview_end = overview_start + count
                if count:
                    group = overviews[overview_start:overview_end]
                    expanded_overviews.append(
                        group.repeat(
                            expand_size,
                            *([1] * (group.ndim - 1)),
                        )
                    )
                crop_start = prefix[overview_start]
                crop_end = prefix[overview_end]
                if crops is not None and crop_end > crop_start:
                    crop_group = crops[crop_start:crop_end]
                    expanded_crops.append(
                        crop_group.repeat(
                            expand_size,
                            *([1] * (crop_group.ndim - 1)),
                        )
                    )
                if num_patches is not None:
                    group_counts = counts[overview_start:overview_end]
                    expanded_counts.extend(group_counts * expand_size)
                overview_start = overview_end
            if overviews.shape[0]:
                model_kwargs["pixel_values"] = torch.cat(
                    expanded_overviews, dim=0
                )
            if crops is not None and crops.shape[0]:
                model_kwargs["patch_pixel_values"] = torch.cat(
                    expanded_crops, dim=0
                )
            elif crops is not None:
                model_kwargs["patch_pixel_values"] = crops[:0]
            if num_patches is not None:
                if isinstance(num_patches, torch.Tensor):
                    model_kwargs["num_patches"] = torch.tensor(
                        expanded_counts,
                        dtype=num_patches.dtype,
                        device=num_patches.device,
                    )
                else:
                    model_kwargs["num_patches"] = expanded_counts
        image_embeds = media.get("image_embeds")
        if image_embeds is not None:
            if not isinstance(image_embeds, torch.Tensor) or image_embeds.ndim < 2:
                raise ValueError("`image_embeds` must have at least two dimensions")
            image_embeds = image_embeds.reshape(-1, image_embeds.shape[-1])
            if sum(placeholder_counts) != image_embeds.shape[0]:
                raise ValueError(
                    "`image_embeds` rows must match image placeholder counts"
                )
            expanded_embeds = []
            offset = 0
            for count in placeholder_counts:
                if count:
                    group = image_embeds[offset : offset + count]
                    expanded_embeds.append(
                        group.repeat(
                            expand_size,
                            *([1] * (group.ndim - 1)),
                        )
                    )
                offset += count
            model_kwargs["image_embeds"] = torch.cat(expanded_embeds, dim=0)
        return input_ids, model_kwargs

    def _prepare_cache_for_generation(
        self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
    ):
        super()._prepare_cache_for_generation(
            generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
        )
        if generation_config.use_cache is False or model_kwargs.get("cache") is not None:
            return
        model_kwargs["cache"] = Step5Cache(self.config.text_config)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        next_sequence_length=None,
        cache=None,
        attention_mask=None,
        inputs_embeds=None,
        is_first_iteration=False,
        **kwargs,
    ):
        if not is_first_iteration and kwargs.get("use_cache", True):
            for key in (
                "pixel_values",
                "patch_pixel_values",
                "num_patches",
                "image_embeds",
            ):
                kwargs.pop(key, None)
        return super().prepare_inputs_for_generation(
            input_ids,
            next_sequence_length=next_sequence_length,
            cache=cache,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

    @can_return_tuple
    @merge_with_config_defaults
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        cache=None,
        output_attentions=None,
        output_hidden_states=None,
        output_router_logits=None,
        logits_to_keep=0,
        return_dict=None,
        pixel_values=None,
        patch_pixel_values=None,
        num_patches=None,
        image_embeds=None,
        **kwargs,
    ):
        text_config = self.config.text_config
        if output_attentions is None:
            output_attentions = bool(text_config.output_attentions)
        if output_hidden_states is None:
            output_hidden_states = bool(text_config.output_hidden_states)
        if output_router_logits is None:
            output_router_logits = bool(text_config.output_router_logits)
        has_media = any(
            value is not None
            for value in (
                pixel_values,
                patch_pixel_values,
                num_patches,
                image_embeds,
            )
        )
        prefilling = cache is None or cache.get_seq_length() == 0
        if has_media:
            if not prefilling:
                raise ValueError("Image inputs are only accepted on the prefill step")
            if (input_ids is None) == (inputs_embeds is None):
                raise ValueError("Provide exactly one of `input_ids` or `inputs_embeds`")
            slots = self._image_slots(input_ids, inputs_embeds)
            features = self.get_multimodal_embeddings(
                pixel_values=pixel_values,
                patch_pixel_values=patch_pixel_values,
                num_patches=num_patches,
                image_embeds=image_embeds,
                slots=slots,
            )
            if features is None:
                raise ValueError("Image inputs did not produce multimodal features")
            if int(slots.sum()) != features.shape[0]:
                raise ValueError("Image feature count does not match placeholder count")
            if input_ids is not None:
                inputs_embeds = self.model.token_embedding(input_ids.masked_fill(slots, 0))
            slots = slots.unsqueeze(-1).to(inputs_embeds.device)
            inputs_embeds = inputs_embeds.masked_scatter(slots, features.to(inputs_embeds))
            input_ids = None
        elif prefilling and input_ids is not None and (input_ids == self.config.image_token_id).any():
            raise ValueError("Image placeholders require image inputs")
        model_output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            output_router_logits=output_router_logits,
            **kwargs,
        )
        hidden_states = model_output.last_hidden_state
        loss = None
        if labels is None:
            selected = _select_logits_positions(hidden_states, logits_to_keep)
            logits = self.lm_head(selected).float()
        else:
            full_logits = self.lm_head(hidden_states).float()
            loss = self.loss_function(logits=full_logits, labels=labels, vocab_size=text_config.vocab, **kwargs)
            logits = _select_logits_positions(full_logits, logits_to_keep)
        return MultimodalMoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=model_output.cache,
            hidden_states=model_output.hidden_states,
            attentions=model_output.attentions,
            router_logits=model_output.router_logits,
        )
