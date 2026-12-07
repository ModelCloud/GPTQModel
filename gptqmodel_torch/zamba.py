# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Zamba's multi-head Mamba decoder and shared dense transformer memory."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import repeat_kv, split_heads
from .hybrid_decoder import HybridDecoder
from .llama import _MLP, _positive_int, _RMSNorm, packed_linear
from .mamba import _convolve, selective_scan


class _Mixer(nn.Module):
    def __init__(self, cfg, index, group):
        super().__init__()
        self.index = index
        size = cfg["hidden_size"]
        inner = size * cfg.get("mamba_expand", 2)
        self.heads = _positive_int(cfg.get("n_mamba_heads", 2), "n_mamba_heads")
        if inner % self.heads:
            raise ValueError("Zamba Mamba heads must divide the expanded width")
        dim = inner // self.heads
        self.rank = cfg["mamba_dt_rank"]
        self.states = cfg.get("mamba_d_state", 16)
        kernel = cfg.get("mamba_d_conv", 4)
        bias = cfg.get("mamba_proj_bias", False)
        self.in_proj = packed_linear(cfg, size, inner * 2, group, bias)
        self.out_proj = packed_linear(cfg, inner, size, group, bias)
        self.conv1d = nn.Conv1d(
            inner, inner, kernel, groups=inner, padding=kernel - 1, bias=cfg.get("mamba_conv_bias", True)
        )
        self.x_proj_weight = nn.Parameter(torch.empty(self.heads, self.rank + 2 * self.states, dim))
        self.dt_proj_weight = nn.Parameter(torch.empty(self.heads, dim, self.rank))
        self.dt_proj_bias = nn.Parameter(torch.empty(self.heads, dim))
        self.A_log = nn.Parameter(torch.empty(self.heads, dim, self.states))
        self.D = nn.Parameter(torch.empty(self.heads, dim))

    def forward(self, x, mask, cache):
        hidden = x if mask is None else x * mask
        signal, gate = self.in_proj(hidden).unflatten(-1, (-1, 2)).unbind(-1)
        signal = _convolve(self.conv1d, signal, mask, cache, self.index).unflatten(-1, (self.heads, -1))
        projected = torch.einsum("blhd,hpd->blhp", signal, self.x_proj_weight)
        step, b, c = projected.split((self.rank, self.states, self.states), dim=-1)
        dt = F.softplus(torch.einsum("blhr,hdr->blhd", step, self.dt_proj_weight) + self.dt_proj_bias).float()
        previous = cache.get_recurrent_state(self.index) if cache is not None else None
        scanned, state = selective_scan(signal, dt, b, c, self.A_log, self.D, previous)
        if cache is not None:
            cache.update_recurrent_state(state, self.index)
        return self.out_proj((scanned.flatten(2) * F.silu(gate)).to(x.dtype))


class _MemoryAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        size = cfg["hidden_size"]
        heads, kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.head_dim = cfg["attention_head_dim"]
        self.groups = heads // kv_heads
        self.scale = (self.head_dim / 2) ** -0.5
        self.q_proj = nn.Linear(2 * size, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(2 * size, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(2 * size, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, size, bias=False)

    def forward(self, x, mask, cache, index):
        q, k, v = (
            split_heads(proj(x), self.head_dim).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        if cache is not None:
            k, v = cache.update(k, v, index)
        y = F.scaled_dot_product_attention(
            q,
            repeat_kv(k, self.groups),
            repeat_kv(v, self.groups),
            attn_mask=mask,
            is_causal=mask is None and q.size(2) > 1,
            scale=self.scale,
        )
        return self.o_proj(y.transpose(1, 2).flatten(2))


class _Memory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        size, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        self.input_layernorm = _RMSNorm(2 * size, eps)
        self.self_attn = _MemoryAttention(cfg)
        self.pre_ff_layernorm = _RMSNorm(size, eps)
        self.feed_forward = _MLP(cfg, None, linear=nn.Linear)
        self.feed_forward.activation = F.gelu if cfg["hidden_act"] == "gelu" else F.silu

    def forward(self, x, original, mask, cache, index):
        joined = self.input_layernorm(torch.cat((x, original), dim=-1))
        return self.feed_forward(self.pre_ff_layernorm(self.self_attn(joined, mask, cache, index)))


class _Recurrent(nn.Module):
    def __init__(self, cfg, index, group):
        super().__init__()
        self.input_layernorm = _RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.mamba = _Mixer(cfg, index, group)

    def forward(self, x, context, mask, padding, cache):
        return x + self.mamba(self.input_layernorm(x), padding, cache)


class _Hybrid(nn.Module):
    def __init__(self, cfg, index, group):
        super().__init__()
        self.index = index
        self.mamba_decoder = _Recurrent(cfg, index, group)
        self.linear = packed_linear(cfg, cfg["hidden_size"], cfg["hidden_size"], group, False)
        if index == cfg["memory_owner"]:
            self.shared_transf = _Memory(cfg)

    def forward(self, x, context, mask, padding, cache):
        original, memory = context
        extra = self.linear(memory(x, original, mask, cache, self.index))
        return x + self.mamba_decoder.mamba(self.mamba_decoder.input_layernorm(x + extra), padding, cache)


class StandaloneZamba(HybridDecoder):
    family = "zamba"

    @staticmethod
    def layer_class(cfg, index, heads, kv_heads, head_dim, group):
        layer = _Hybrid if cfg["layers_block_type"][index] == "hybrid" else _Recurrent
        return layer(cfg, index, group)

    def __init__(self, config):
        cfg = {
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
            "num_key_value_heads": 16,
            "hidden_act": "gelu",
            **config,
        }
        if (
            cfg.get("num_mem_blocks", 1) != 1
            or cfg.get("use_mem_rope")
            or cfg.get("mlp_bias")
            or cfg.get("attention_bias")
        ):
            raise ValueError("Zamba requires one shared bias-free non-rotary transformer block")
        size = cfg["hidden_size"]
        heads = _positive_int(cfg["num_attention_heads"], "num_attention_heads")
        if cfg.get("attention_hidden_size") not in (None, 2 * size) or cfg.get("hidden_mamba_act", "silu") != "silu":
            raise ValueError("Unsupported Zamba memory or Mamba activation configuration")
        if cfg.get("sliding_window") is not None or cfg["hidden_act"] not in ("silu", "gelu"):
            raise ValueError("Unsupported Zamba attention window or MLP activation")
        cfg["attention_head_dim"] = cfg.get("attention_head_dim") or cfg.get("head_dim") or 2 * size // heads
        cfg["head_dim"] = cfg["attention_head_dim"]
        if cfg.get("mamba_dt_rank", "auto") == "auto":
            cfg["mamba_dt_rank"] = (size + 15) // 16
        layers = cfg["num_hidden_layers"]
        schedule = cfg.pop("layer_types", None) or cfg.get("layers_block_type")
        if schedule is None:
            period = _positive_int(cfg.get("attn_layer_period", 6), "attn_layer_period")
            offset = cfg.get("attn_layer_offset", 4)
            schedule = [
                "hybrid" if i == 2 or (i >= 3 and (i - 3) % period == offset) else "mamba" for i in range(layers)
            ]
        if len(schedule) != layers or set(schedule) - {"mamba", "linear_attention", "hybrid"}:
            raise ValueError("Invalid Zamba layer schedule")
        cfg["layers_block_type"] = schedule
        cfg["memory_owner"] = next((i for i, t in enumerate(schedule) if t == "hybrid"), None)
        super().__init__(cfg)

    def rotary_embeddings(self, position_ids, dtype):
        return None

    def layer_context(self, x, rotations):
        owner = self.config["memory_owner"]
        memory = self.model.layers[owner].shared_transf if owner is not None else None
        return x, memory
