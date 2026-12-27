# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Hymba decoder compatible with NVIDIA's Base and Instruct checkpoints."""

import math
from contextlib import nullcontext
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .attention import repeat_kv, split_heads
from .hymba_cache import _HymbaCache, _HymbaStep, _MemoryLayout
from .llama import (
    _MLP,
    _dynamic_ntk_frequencies,
    _positive_float,
    _positive_int,
    _RMSNorm,
    _StandaloneDecoder,
    packed_linear,
)
from .llama_layers import TwoProjectionMLP
from .mamba import causal_depthwise, selective_scan
from .mixtral import SparseExpertMLP
from .nn import apply_rotary, rotary_cos_sin
from .outputs import DecoderOutput


def _nonnegative(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _kv_sources(config, depth):
    sources = list(range(depth))
    groups = config.get("kv_reuse_group")
    if groups is None:
        interval = config.get("kv_reuse_every_i_layer", -1)
        if type(interval) is not int:
            raise ValueError("kv_reuse_every_i_layer must be an integer")
        return tuple(i - i % interval for i in sources) if interval > 0 else tuple(sources)
    assigned = set()
    for group in groups:
        if not isinstance(group, (list, tuple)) or len(group) < 2:
            raise ValueError("Hymba KV reuse needs a producer followed by distinct consumers")
        producer, *consumers = group
        for index in group:
            if type(index) is not int or not 0 <= index < depth or index in assigned or index < producer:
                raise ValueError("Hymba KV groups must use distinct, ordered producer and consumer indices")
            assigned.add(index)
        for index in consumers:
            sources[index] = producer
    return tuple(sources)


class _HymbaAttention(nn.Module):
    def __init__(self, config, heads, kv_heads, width):
        super().__init__()
        self.width = width
        self.value_width = config["mamba_width"] // heads
        self.groups = heads // kv_heads
        self.dropout = config.get("attention_dropout", 0.0)
        norm = config.get("kq_norm")
        self.q_norm = self.k_norm = nn.Identity()
        if norm == "rms":
            self.q_norm, self.k_norm = (_RMSNorm(width, 1e-6) for _ in range(2))
        elif norm == "perhead-rms":
            self.q_norm = _RMSNorm((1, heads, 1, width), 1e-6)
            self.k_norm = _RMSNorm((1, kv_heads, 1, width), 1e-6)

    def forward(self, query, key, value, index, window, step, rotations, shared):
        query = self.q_norm(split_heads(query, self.width).transpose(1, 2))
        if rotations is not None:
            query = apply_rotary(query, *rotations)
        if shared is None:
            key = self.k_norm(split_heads(key, self.width).transpose(1, 2))
            if rotations is not None:
                key = apply_rotary(key, *rotations)
            value = split_heads(value, self.value_width).transpose(1, 2)
            shared = step.update_kv(index, key, value)
        key, value, start = shared
        attended = F.scaled_dot_product_attention(
            query, repeat_kv(key, self.groups), repeat_kv(value, self.groups),
            attn_mask=step.attention_mask(start, window), dropout_p=self.dropout if self.training else 0.0,
        )
        return attended.transpose(1, 2).flatten(2), shared


class _HymbaMixer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        hidden, inner = config["hidden_size"], config["mamba_width"]
        self.index = index
        self.window = config["attention_windows"][index]
        self.source = config["kv_sources"][index]
        self.rank, self.states = config["mamba_dt_rank"], config["mamba_d_state"]
        self.activation = ACT2FN[config.get("hidden_act", "silu")]
        self.owns_kv = self.source == index
        widths = (kv_heads * head_dim, kv_heads * (inner // heads)) if self.owns_kv else ()
        self.in_sections = (hidden, *widths, inner, inner)
        bias = config.get("mamba_proj_bias", False)
        self.in_proj = packed_linear(config, hidden, sum(self.in_sections), group, bias)
        self.out_proj = packed_linear(config, inner, hidden, group, bias)
        kernel = config["mamba_d_conv"]
        self.conv1d = nn.Conv1d(
            inner, inner, kernel, groups=inner, padding=kernel - 1, bias=config.get("mamba_conv_bias", True),
        )
        self.x_proj = nn.ModuleList([nn.Linear(inner, self.rank + 2 * self.states, bias=False)])
        self.dt_proj = nn.ModuleList([nn.Linear(self.rank, inner)])
        self.A_log = nn.ParameterList([nn.Parameter(torch.empty(inner, self.states))])
        self.D = nn.ParameterList([nn.Parameter(torch.empty(inner))])
        self.self_attn = _HymbaAttention(config, heads, kv_heads, head_dim)
        eps = config["rms_norm_eps"]
        self.pre_avg_layernorm1 = _RMSNorm(inner, eps)
        self.pre_avg_layernorm2 = _RMSNorm(inner, eps)
        self.inner_norms = config.get("mamba_inner_layernorms", True)
        if self.inner_norms:
            self.dt_layernorm = _RMSNorm(self.rank, eps)
            self.B_layernorm = _RMSNorm(self.states, eps)
            self.C_layernorm = _RMSNorm(self.states, eps)

    def forward(self, hidden, step, rotations, shared):
        cache, row_mask = step.cache, step.signal_mask
        query, *projected_kv, signal, gate = (self.in_proj(hidden) * row_mask).split(self.in_sections, dim=-1)
        key, value = projected_kv if self.owns_kv else (None, None)
        attn, shared = self.self_attn(query, key, value, self.index, self.window, step, rotations, shared)

        signal = causal_depthwise(self.conv1d, signal.transpose(1, 2), cache, self.index)
        signal = self.activation(signal).transpose(1, 2) * row_mask
        delta, b, c = self.x_proj[0](signal).split((self.rank, self.states, self.states), dim=-1)
        if self.inner_norms:
            delta, b, c = self.dt_layernorm(delta), self.B_layernorm(b), self.C_layernorm(c)
        time_proj = self.dt_proj[0]
        # The released SSM adds the step bias in FP32 immediately before softplus.
        delta = F.softplus(F.linear(delta, time_proj.weight).float() + time_proj.bias.float())
        prior = cache.get_recurrent_state(self.index) if cache is not None else None
        scanned, state = selective_scan(signal, delta, b, c, self.A_log[0], self.D[0], prior)
        if cache is not None:
            cache.update_recurrent_state(state, self.index)
        scanned = (scanned * F.silu(gate.float())).to(signal.dtype)
        mixed = (self.pre_avg_layernorm1(attn) + self.pre_avg_layernorm2(scanned)) * 0.5
        return self.out_proj(mixed), shared


class _ReluSquaredExpert(TwoProjectionMLP):
    def __init__(self, config, group):
        super().__init__(
            config["hidden_size"], config["intermediate_size"],
            bias=False, linear=partial(packed_linear, config, group_size=group),
        )
        self.act_fn = ACT2FN["relu2"]


class _HymbaExperts(SparseExpertMLP):
    router_name = "router"

    def __init__(self, config, group):
        self.expert_class = _MLP if config.get("mlp_hidden_act", "silu") == "silu" else _ReluSquaredExpert
        if config["local_experts"] == 1:
            nn.Module.__init__(self)
            self.router = None
            self.experts = nn.ModuleList([self.expert_class(config, group)])
        else:
            super().__init__(config, group, renormalize=False)

    def forward(self, hidden):
        return self.experts[0](hidden) if self.router is None else super().forward(hidden)


class _HymbaLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = _RMSNorm(width, eps)
        self.mamba = _HymbaMixer(config, index, heads, kv_heads, head_dim, group)
        self.has_mlp = config["hymba_has_mlp"]
        if self.has_mlp:
            self.pre_moe_layernorm = _RMSNorm(width, eps)
            self.moe = _HymbaExperts(config, group)

    def forward(self, hidden, step, rotations, shared):
        mixed, kv = self.mamba(self.input_layernorm(hidden), step, rotations, shared)
        hidden = hidden + mixed
        if self.has_mlp:
            hidden = hidden + self.moe(self.pre_moe_layernorm(hidden))
        return hidden, kv


class StandaloneHymba(_StandaloneDecoder):
    family = "hymba"
    final_norm_name = "final_layernorm"
    dispatch_model_masks = True
    layer_class = _HymbaLayer

    def __init__(self, config):
        config = {
            "hidden_size": 4096, "vocab": 65536, "intermediate_size": 14336, "layers_hidden": 32,
            "attention_heads": 32, "key_value_heads": 8, "mamba_d_state": 16, "mamba_d_conv": 4,
            "rms_norm_eps": 1e-6, "mamba_dt_rank": "auto", "mamba_expand": 2, "mamba_conv_bias": True,
            "experts": 16, "experts_per_token": 2, "max_position_embeddings": 262144,
            **config,
        }
        hidden = _positive_int(config["hidden_size"], "hidden_size")
        heads = _positive_int(config["attention_heads"], "attention_heads")
        depth = _positive_int(config["layers_hidden"], "layers_hidden")
        width = int(_positive_float(config["mamba_expand"], "mamba_expand") * hidden)
        config["key_value_heads"] = config["key_value_heads"] or heads
        if width < heads or hidden % heads or width % heads:
            raise ValueError("Hymba attention heads must divide both hidden and Mamba widths")
        if (
            config.get("attn_hidden_size", -1) not in (-1, hidden)
            or config.get("kq_head_dim", -1) not in (-1, hidden // heads)
            or config.get("head_dim", hidden // heads) != hidden // heads
            or config.get("v_head_dim", -1) not in (-1, width // heads)
        ):
            raise ValueError("Hymba fused projection geometry must match its hidden and Mamba widths")
        if config.get("layer_type", ["h"] * depth) != ["h"] * depth or config.get("mamba", 1) != 1:
            raise ValueError("Hymba requires one parallel attention/SSM head in each layer")
        conv_dims = {str(i): width for i in range(depth)}
        if config.get("conv_dim") is not None and any(conv_dims.get(str(i)) != w for i, w in config["conv_dim"].items()):
            raise ValueError("Hymba conv_dim must match the expanded Mamba width")
        if config.get("kq_norm") not in (None, "none", "rms", "perhead-rms"):
            raise ValueError("Unsupported Hymba Q/K norm")
        if config.get("mlp_hidden_act", "silu") not in ("silu", "relu2"):
            raise ValueError("Hymba experts support silu or relu2")
        if config.get("mamba_dt_rank") == "auto":
            config["mamba_dt_rank"] = math.ceil(hidden / 16)
        for name in ("mamba_d_state", "mamba_d_conv", "mamba_dt_rank"):
            _positive_int(config[name], name)
        experts = _positive_int(config["experts"], "experts")
        top_k = 1 if experts == 1 else _positive_int(config["experts_per_token"], "experts_per_token")
        if top_k > experts:
            raise ValueError("num_experts_per_tok exceeds num_experts")
        global_layers = config.get("global_attn_idx") or ()
        if any(type(i) is not int or not 0 <= i < depth for i in global_layers):
            raise ValueError("global_attn_idx contains an invalid layer index")
        sliding = config.get("sliding_window")
        if sliding is not None:
            _positive_int(sliding, "sliding_window")
        attention_windows = tuple(None if i in global_layers else sliding for i in range(depth))
        sources = _kv_sources(config, depth)
        ffn = _nonnegative(config["intermediate_size"], "intermediate_size")
        super().__init__({
            **config,
            "intermediate_size": max(ffn, 1),
            "mamba_width": width,
            "sliding_window": None,
            "attention_windows": attention_windows,
            "kv_sources": sources,
            "hymba_has_mlp": bool(ffn),
            "local_experts": experts,
            "experts_per_token": top_k,
            "mlp_bias": False,
        })
        self.config["sliding_window"] = sliding
        self.config["intermediate_size"] = ffn
        self.keep_in_fp32 = tuple(f"model.layers.{i}.mamba.A_log.0" for i in range(depth))
        self.memory_layout = _MemoryLayout(
            _nonnegative(config.get("memory_tokens", 0), "memory_tokens"),
            _nonnegative(config.get("memory_tokens_interspersed_every", 0), "memory_tokens_interspersed_every"),
        )
        self.has_memory_tokens = bool(self.memory_layout.count)
        if self.has_memory_tokens:
            self.model.memory_tokens = nn.Parameter(torch.empty(self.memory_layout.count, hidden))

        self.sources = sources
        self.last_consumers = {source: i for i, source in enumerate(sources) if i != source}
        cache_windows = [None if w is None else w + 1 for w in attention_windows]
        for i, source in enumerate(sources):
            if attention_windows[i] is None:
                cache_windows[source] = None
        self.layer_windows = tuple(cache_windows)
        self.use_rope = config.get("rope", False)
        self.rope_kind = config.get("rope_type") or "default"
        if self.rope_kind not in ("default", "ntk", "dynamic_ntk"):
            raise ValueError("Unsupported Hymba rotary type")
        if self.use_rope and self.rope_kind != "default":
            self.original_positions = _positive_int(config.get("orig_max_position_embeddings"), "orig_max_position_embeddings")
            maximum = _positive_int(config["max_position_embeddings"], "max_position_embeddings")
            if self.head_dim <= 2 or maximum < self.original_positions:
                raise ValueError("Hymba NTK needs a head width above two and a valid context extension")
            if self.rope_kind == "ntk":
                self.rope["theta"] *= (2 * maximum / self.original_positions - 1) ** (self.head_dim / (self.head_dim - 2))
        self.dispatch_full_prefill = self.use_rope and self.rope_kind == "dynamic_ntk"

    def _dispatch_settings(self, **kwargs):
        # Keep logical radix pages available for the sparse memory-register
        # stream; only ordinary text KV is evicted from local layer pages.
        return {**super()._dispatch_settings(**kwargs), "layer_windows": self.layer_windows}

    def rotary_embeddings(self, position_ids, dtype):
        if not self.use_rope:
            return None
        if self.rope_kind != "dynamic_ntk":
            return super().rotary_embeddings(position_ids, dtype)
        inverse = _dynamic_ntk_frequencies(
            position_ids, self.head_dim, self.rope["theta"], 2, self.original_positions, position_ids.max() + 1,
        )
        cos, sin = rotary_cos_sin(position_ids, inverse, dtype)
        return cos[:, None], sin[:, None]

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *, inputs_embeds=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        if input_ids is not None and input_ids.ndim != 2:
            raise ValueError("input_ids must be a matrix of token IDs")
        hidden = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.ndim != 3 or not hidden.size(1) or hidden.size(2) != self.config["hidden_size"]:
            raise ValueError("Hymba requires a nonempty batch of embeddings with its hidden width")
        if cache is not None and not use_cache:
            raise ValueError("Hymba cache requires use_cache=True")
        if use_cache and cache is None:
            cache = _HymbaCache(self.layer_windows, id(self))
        if isinstance(cache, _HymbaCache):
            if cache.owner != id(self) or (cache.padding is not None and cache.padding.size(0) != hidden.size(0)):
                raise ValueError("Hymba cache has a different owner or batch size")
        elif cache is not None and not getattr(cache, "is_paged_dispatch_cache", False):
            raise TypeError("Hymba requires a Hymba or paged cache")
        context = cache.advance() if isinstance(cache, _HymbaCache) else nullcontext()
        with context:
            return self._decode(hidden, position_ids, attention_mask, cache)

    def _decode(self, hidden, position_ids, attention_mask, cache):
        offset = cache.get_seq_length() if cache is not None else 0
        if attention_mask is not None and (
            attention_mask.ndim != 2 or attention_mask.size(0) != hidden.size(0)
            or attention_mask.size(1) not in (hidden.size(1), offset + hidden.size(1))
        ):
            raise ValueError("Hymba attention_mask must cover current or all text tokens")
        step = _HymbaStep(
            hidden,
            attention_mask,
            position_ids,
            self.memory_layout,
            self.model.memory_tokens if self.has_memory_tokens else None,
            offset,
            cache,
        )
        hidden = step.hidden
        rotations = self.rotary_embeddings(step.positions, hidden.dtype)
        producers = {}
        for index, (layer, source) in enumerate(zip(self.model.layers, self.sources, strict=True)):
            hidden, shared = layer(hidden, step, rotations, producers.get(source))
            if index == self.last_consumers.get(source):
                del producers[source]
            elif index in self.last_consumers:
                producers[index] = shared
        return DecoderOutput(self.project_logits(step.finish(self.model.final_layernorm(hidden))), cache)
