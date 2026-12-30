# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-5 Next channel-wise delta attention and pooled sparse NoPE MLA."""

import torch
from torch import nn
from torch.nn import functional as F

from .deepseek import _LatentAttn
from .deepseek_v32 import _IndexedAttn
from .llama import _RMSNorm, packed_linear
from .mamba import causal_convolution
from .qwen_delta import l2norm, recurrent_delta


class _Glm5DeltaAttn(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.index = index
        self.head_dim = config["linear_head_dim"]
        self.attn_heads = config["linear_num_heads"]
        self.kernel = config["linear_conv_kernel_dim"]
        self.lower_bound = config["linear_lower_bound"]
        width, projected = config["hidden_size"], self.attn_heads * self.head_dim
        for name in ("q", "k", "v"):
            self.add_module(name, packed_linear(config, width, projected, group, False))
            self.add_module(f"{name}_conv1d", nn.Conv1d(projected, projected, self.kernel, groups=projected, bias=False))
        self.b_proj = nn.Linear(width, self.attn_heads, bias=False)
        self.f_a_proj = nn.Linear(width, self.head_dim, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, projected, bias=False)
        self.g_a_proj = nn.Linear(width, self.head_dim, bias=False)
        self.g_b_proj = nn.Linear(self.head_dim, projected, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.attn_heads))
        self.dt_bias = nn.Parameter(torch.zeros(projected))
        self.o_norm = _RMSNorm(self.head_dim, config["rms_norm_eps"])
        self.out = packed_linear(config, projected, width, group, False)

    def convolve(self, signal):
        weight = torch.cat((self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight))
        return F.conv1d(signal.to(weight.dtype), weight, padding=self.kernel - 1, groups=weight.size(0))

    def forward(self, x, mask, cache):
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        raw = torch.cat((self.q(x), self.k(x), self.v(x)), dim=-1).transpose(1, 2)
        mixed = F.silu(causal_convolution(self.convolve, self.kernel, raw, cache, self.index)).transpose(1, 2).to(x.dtype)
        q, k, v = (value.unflatten(-1, (-1, self.head_dim)).transpose(1, 2).float() for value in mixed.chunk(3, -1))
        beta = self.b_proj(x).sigmoid().transpose(1, 2).float()
        decay = self.f_b_proj(self.f_a_proj(x)).float() + self.dt_bias
        decay = decay.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)
        decay_rate = self.A_log.float().exp()[None, :, None, None]
        log_decay = (-decay_rate * F.softplus(decay) if self.lower_bound is None
                     else self.lower_bound * (decay_rate * decay).sigmoid())
        state = None if cache is None else cache.get_recurrent_state(self.index)
        output, state = recurrent_delta(l2norm(q) * self.head_dim**-0.5, l2norm(k), v, log_decay, beta, state)
        if cache is not None:
            cache.update_recurrent_state(state, self.index)
        gate = self.g_b_proj(self.g_a_proj(x)).unflatten(-1, (self.attn_heads, self.head_dim))
        normalized = self.o_norm(output.to(x.dtype).float())
        return self.out((normalized * gate.float().sigmoid()).flatten(-2).to(x.dtype))


class _Glm5KPool(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.index = index
        self.group = config["index_kpool"]
        self.heads = config["index_n_heads"]
        self.width = config["index_head_dim"]
        self.top_groups = config["index_topk"] // self.group
        self.include_tail = config["index_kpool_always_select_tail"]
        self.softmax_scale = self.width**-0.5
        hidden = config["hidden_size"]
        self.index_kpool_compress_ape = nn.Parameter(torch.zeros(self.group, self.width))
        self.index_kpool_compress_gate = nn.Parameter(torch.empty(self.width, hidden))
        self.wq_b = nn.Linear(config["latent_projection"].query_rank, self.heads * self.width, bias=False)
        self.wk = nn.Linear(hidden, self.width, bias=False)
        self.k_norm = nn.LayerNorm(self.width, eps=1e-6)
        self.weights_proj = nn.Linear(hidden, self.heads, bias=False)

    def pool(self, hidden, counts, cache):
        length, group = hidden.size(1), self.group
        local = counts[:, -length - 1:]
        token_offsets = local[:, 1:] - local[:, :1] + local[:, :1] % group - 1
        previous = cache.get_compression_tail(self.index) if cache is not None else None
        capacity = (length + group - 1) // group + int(previous is not None)
        keys = self.k_norm(self.wk(hidden))
        gates = F.linear(hidden, self.index_kpool_compress_gate)
        raw = torch.cat((keys, gates), dim=-1)
        slots = raw.new_zeros(raw.size(0), capacity + 1, group, raw.size(-1))
        if previous is not None:
            slots[:, 0] = previous
        live_batch, live_token = torch.where(local.diff(dim=1) > 0)
        slots.flatten(1, 2)[live_batch, token_offsets[live_batch, live_token]] = raw[live_batch, live_token]
        block_keys, block_gates = slots[:, :capacity].chunk(2, dim=-1)
        weights = (block_gates.float() + self.index_kpool_compress_ape.float()).softmax(-2)
        pooled = (weights.to(block_keys.dtype) * block_keys).sum(-2)
        if cache is None:
            return pooled
        completed = local[:, -1] // group - local[:, 0] // group
        row = torch.arange(raw.size(0), device=raw.device)
        tail = slots[row, completed]
        return cache.update_compressed_states(pooled, self.index, counts, length, group, tail=tail)

    def forward(self, hidden, latent, counts, cache, capacity):
        group, length = self.group, hidden.size(1)
        keys = self.pool(hidden, counts, cache)
        query = self.wq_b(latent).unflatten(-1, (self.heads, self.width))
        scores = torch.matmul(query.float(), keys.float().transpose(-1, -2).unsqueeze(1))
        scores = F.relu(scores * self.softmax_scale)
        weights = self.weights_proj(hidden.to(self.weights_proj.weight.dtype)).float()
        weights = weights * self.heads**-0.5
        scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        end = counts[:, -length:].unsqueeze(-1)
        live = (counts[:, -length - 1:].diff(dim=1) > 0).unsqueeze(-1)
        available = torch.arange(keys.size(1), device=hidden.device) < end // group
        scores = scores.masked_fill(~(available & live), -torch.inf)
        # Resolve equal scores by group position, independently of the page capacity.
        selected = scores.argsort(dim=-1, descending=True, stable=True)[..., :self.top_groups]
        valid = scores.gather(-1, selected).isfinite()
        positions = selected.unsqueeze(-1) * group + torch.arange(group, device=hidden.device)
        positions = positions.masked_fill(~valid.unsqueeze(-1), -1).flatten(-2)
        if self.include_tail:
            tail = end // group * group + torch.arange(group - 1, device=hidden.device)
            positions = torch.cat((positions, tail.masked_fill((tail >= end) | ~live, -1)), dim=-1)
        logical = counts[:, 1:] - 1
        physical = torch.arange(logical.size(1), device=hidden.device).expand_as(logical)
        inverse = torch.zeros_like(physical)
        batch, token = torch.where(counts.diff(dim=1) > 0)
        inverse[batch, logical[batch, token]] = token
        return inverse[:, None].expand(-1, length, -1).gather(
            -1, positions.clamp(0, capacity - 1)
        ).masked_fill(positions < 0, capacity)


class _Glm5NopeAttn(_LatentAttn):
    indexed_attention = True
    pack_latent_adapters = False

    def __init__(self, config, index, heads, kv_heads, head_dim, group, *, own_indexer):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.indexer = _Glm5KPool(config, index) if own_indexer else None

    def rotate(self, tensor, rotations):
        return tensor

    def _cache_and_select(self, x, query_residual, rotations, latent, kr, counts, cache, index_selection):
        latent, kr, _ = super()._cache_and_select(x, query_residual, rotations, latent, kr, counts, cache, index_selection)
        capacity = latent.size(-2)
        if self.indexer is not None:
            index_selection.indices = self.indexer(x, query_residual, counts, cache, capacity)
        if index_selection.indices is None:
            raise ValueError("GLM-5 Next shared indexer requires a preceding pooled selection")
        selected = _IndexedAttn._selection_mask(x, index_selection.indices, capacity)
        return latent, kr, x.new_zeros(selected.shape).masked_fill_(~selected, torch.finfo(x.dtype).min)
