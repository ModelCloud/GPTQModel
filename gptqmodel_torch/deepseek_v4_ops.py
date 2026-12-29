# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared DeepSeek V4 hyperconnections, expert routing and compressed attention operations."""

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .attention import repeat_kv
from .llama_layers import clamped_glu


class DeepseekV4UnweightedRMSNorm(nn.Module):
    def __init__(self, eps):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, x):
        scale = (x.float().square().mean(-1, keepdim=True) + self.variance_epsilon).rsqrt()
        return x * scale.to(x.dtype)


class DeepseekV4RMSNorm(DeepseekV4UnweightedRMSNorm):
    def __init__(self, width, eps):
        super().__init__(eps)
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, hidden_states):
        state = hidden_states.float()
        variance = state.square().mean(-1, keepdim=True)
        state = state * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * state).to(hidden_states.dtype)


def sinkhorn_balance(mix, steps, eps):
    for _ in range(steps):
        mix = mix / (mix.sum(dim=-1, keepdim=True) + eps)
        mix = mix / (mix.sum(dim=-2, keepdim=True) + eps)
    return mix


class DeepseekV4HyperConnection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hc_mult = m = config.hc_mult
        self.hc_eps = config.hc_eps
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.fn = nn.Parameter(torch.empty(m * (m + 2), m * config.hidden_size))
        self.base = nn.Parameter(torch.zeros(m * (m + 2)))
        self.scale = nn.Parameter(torch.ones(3))
        self.input_norm = DeepseekV4UnweightedRMSNorm(config.rms_norm_eps)

    def forward(self, hidden_streams):
        m = self.hc_mult
        mixes = F.linear(self.input_norm(hidden_streams.flatten(-2).float()), self.fn.float())
        pre, post, mix = mixes.split((m, m, m * m), -1)
        pre_b, post_b, mix_b = self.base.split((m, m, m * m))
        pre = (pre * self.scale[0] + pre_b).sigmoid() + self.hc_eps
        post = (post * self.scale[1] + post_b).sigmoid() * 2
        mix = (mix * self.scale[2] + mix_b).unflatten(-1, (m, m)).softmax(-1) + self.hc_eps
        mix = mix / (mix.sum(dim=-2, keepdim=True) + self.hc_eps)
        mix = sinkhorn_balance(mix, self.hc_sinkhorn_iters - 1, self.hc_eps)
        return post, mix, (pre[..., None] * hidden_streams).sum(-2).to(hidden_streams.dtype)

    @staticmethod
    def combine(residual, branch, post, mix):
        dtype = residual.dtype
        return (
            post.to(dtype).unsqueeze(-1) * branch.unsqueeze(-2)
            + mix.to(dtype).transpose(-1, -2) @ residual
        )


class DeepseekV4HyperHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hc_fn = nn.Parameter(torch.empty(config.hc_mult, config.hc_mult * config.hidden_size))
        self.hc_base = nn.Parameter(torch.zeros(config.hc_mult))
        self.hc_scale = nn.Parameter(torch.ones(1))
        self.eps = config.hc_eps
        self.input_norm = DeepseekV4UnweightedRMSNorm(config.rms_norm_eps)

    def forward(self, x):
        logits = F.linear(self.input_norm(x.flatten(-2).float()), self.hc_fn.float())
        pre = (logits * self.hc_scale + self.hc_base).sigmoid() + self.eps
        return (x * pre[..., None]).sum(-2).to(x.dtype)


def _rotate(x, angles, inverse=False):
    cos, sin = angles
    if x.ndim == 4:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    width = cos.shape[-1]
    vals = x[..., -width:]
    turn = torch.stack((-vals[..., 1::2], vals[..., 0::2]), dim=-1).flatten(-2)
    rotated = vals.float() * cos.float() + turn.float() * (-sin if inverse else sin).float()
    return torch.cat((x[..., :-width], rotated.to(x.dtype)), dim=-1)


class DeepseekV4MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.n_shared_experts * config.moe_intermediate_size
        self.gate = nn.Linear(config.hidden_size, d, bias=config.mlp_bias)
        self.up = nn.Linear(config.hidden_size, d, bias=config.mlp_bias)
        self.down = nn.Linear(d, config.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]
        self.limit = config.swiglu_limit

    def forward(self, x):
        return self.down(clamped_glu(self.gate(x), self.up(x), self.act_fn, self.limit))


class _Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(config.n_routed_experts, config.hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(config.n_routed_experts))
        self.score_fn = ACT2FN[config.scoring_func]
        self.hidden_dim = config.hidden_size
        self.num_experts = config.n_routed_experts
        self.top_k = config.experts_per_token
        self.routed_scaling_factor = config.routed_scaling_factor

    def forward(self, hidden_states, input_ids=None):
        logits = F.linear(hidden_states.reshape(-1, self.weight.size(1)), self.weight)
        scores = self.score_fn(logits)
        if input_ids is None:
            ids = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
        else:
            ids = self.tid2eid[input_ids.reshape(-1)].long()
        weights = scores.gather(-1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        weights = weights * self.routed_scaling_factor
        return logits, weights, ids


class DeepseekV4TopKRouter(_Router):
    pass


class DeepseekV4HashRouter(_Router):
    def __init__(self, config):
        super().__init__(config)
        del self.e_score_correction_bias
        self.register_buffer("tid2eid", torch.zeros(config.vocab, self.top_k, dtype=torch.long))


class DeepseekV4GroupedLinear(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.groups = config.o_groups
        self.weight = nn.Parameter(
            torch.empty(self.groups * config.o_lora_rank, config.attention_heads * config.head_dim // self.groups)
        )

    def forward(self, x):
        return torch.einsum("bsgd,god->bsgo", x, self.weight.reshape(self.groups, -1, self.weight.shape[-1]))


class _Compression(nn.Module):
    def __init__(self, config, layer_idx, width, overlap):
        super().__init__()
        self.layer_idx = layer_idx
        self.compress_rate = config.compress_rates[config.layer_types[layer_idx]]
        self.head_dim = width
        self.overlap_groups = int(overlap)
        channels = width * (1 + self.overlap_groups)
        self.position_bias = nn.Parameter(torch.zeros(self.compress_rate, channels))
        self.kv_proj = nn.Linear(config.hidden_size, channels, bias=False)
        self.gate = nn.Linear(config.hidden_size, channels, bias=False)
        self.kv_norm = DeepseekV4RMSNorm(width, config.rms_norm_eps)

    def _pool(self, x, counts, cache, name):
        batch, length, _ = x.shape
        r = self.compress_rate
        tail_len = r * (self.overlap_groups + 1)
        raw = torch.cat(
            (self.kv_proj(x.to(self.kv_proj.weight.dtype)), self.gate(x.to(self.gate.weight.dtype))), -1
        )
        past = counts[:, -(length + 1)]
        offset = past.remainder(r)
        prefix = r * self.overlap_groups
        n = (
            (length + r - 1) // r
            if cache is None or cache.get_compression_tail(self.layer_idx, name) is None
            else (length + 2 * r - 2) // r
        )
        storage = raw.new_zeros(batch, prefix + n * r + r, raw.shape[-1])
        if cache is not None:
            old_tail = cache.get_compression_tail(self.layer_idx, name)
            if old_tail is not None:
                storage[:, :tail_len] = old_tail
        row = torch.arange(batch, device=x.device)[:, None]
        current = counts[:, -length:]
        valid = current > counts[:, -length - 1 : -1]
        slots = prefix + offset[:, None] + current - past[:, None] - 1
        storage[row.expand_as(slots)[valid], slots[valid]] = raw[valid]
        groups = storage.unfold(1, tail_len, r)[:, :n].transpose(-1, -2)
        values, gates = groups.chunk(2, -1)
        if self.overlap_groups:
            values = torch.cat((values[:, :, :r, : self.head_dim], values[:, :, r:, self.head_dim :]), dim=2)
            gates = torch.cat(
                (
                    gates[:, :, :r, : self.head_dim] + self.position_bias[:, : self.head_dim],
                    gates[:, :, r:, self.head_dim :] + self.position_bias[:, self.head_dim :],
                ),
                dim=2,
            )
            gates = gates.clone()
            gates[:, 0, :r] = gates[:, 0, :r].masked_fill((past < r)[:, None, None], -torch.inf)
        else:
            gates = gates + self.position_bias
        probabilities = gates.softmax(dim=2, dtype=torch.float32).to(values.dtype)
        pooled = (values * probabilities).sum(dim=2)
        pooled = self.kv_norm(pooled).to(x.dtype)
        starts = (past[:, None] // r + torch.arange(n, device=x.device)) * r
        pooled = _rotate(pooled, self.rotary_emb(pooled, starts, "compress"))
        if cache is not None:
            end = (current[:, -1] // r - past // r) * r
            tail = storage[row, end[:, None] + torch.arange(tail_len, device=x.device)]
            pooled = cache.update_compressed_states(pooled, self.layer_idx, counts, length, r, name, tail, groups)
        visible = torch.arange(pooled.size(1), device=x.device)[None, None, :] < (current // r)[:, :, None]
        return pooled, visible & valid[:, :, None]


class DeepseekV4IndexerScorer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weights_proj = nn.Linear(config.hidden_size, config.index_n_heads, bias=False)
        self.scaling = config.index_head_dim**-0.5
        self.weight_scale = config.index_n_heads**-0.5

    def forward(self, q, compressed_kv, hidden_states):
        similarities = torch.einsum("bshd,bkd->bshk", q.float(), compressed_kv.float()).relu()
        importance = (
            self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float()
            * self.weight_scale
            * self.scaling
        )
        return (similarities * importance[..., None]).sum(-2)


class DeepseekV4Indexer(_Compression):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx, config.index_head_dim, True)
        self.num_heads = config.index_n_heads
        self.index_topk = config.index_topk
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.rotary_emb = self.rotary_class(config)
        self.scorer = DeepseekV4IndexerScorer(config)

    def forward(self, hidden_states, q_residual, position_ids, attention_mask, cache=None, **kwargs):
        keys, allowed = self._pool(hidden_states, attention_mask, cache, "indexer")
        q = self.q_b_proj(q_residual.to(self.q_b_proj.weight.dtype)).unflatten(-1, (self.num_heads, self.head_dim))
        q = _rotate(q, self.rotary_emb(hidden_states, position_ids, "compress"))
        scores = self.scorer(q, keys, hidden_states).masked_fill(~allowed, -torch.inf)
        values, selected = scores.topk(min(self.index_topk, keys.size(1)))
        return selected.masked_fill(values.isneginf(), -1)


class DeepseekV4Compressor(_Compression):
    def __init__(self, config, layer_idx):
        sparse = config.layer_types[layer_idx] == "compressed_sparse_attention"
        super().__init__(config, layer_idx, config.head_dim, sparse)
        self.rotary_emb = self.rotary_class(config)
        self.indexer = self.indexer_class(config, layer_idx) if sparse else None

    def forward(self, hidden_states, q_residual, position_ids, attention_mask, cache=None, **kwargs):
        keys, allowed = self._pool(hidden_states, attention_mask, cache, "compressor")
        if self.indexer is not None:
            indices = self.indexer(hidden_states, q_residual, position_ids, attention_mask, cache)
            accepted = allowed.new_zeros(*allowed.shape[:-1], allowed.size(-1) + 1)
            accepted.scatter_(-1, indices.masked_fill(indices < 0, allowed.size(-1)), True)
            allowed = accepted[..., :-1]
        return keys.unsqueeze(1), allowed


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    sinks = module.sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
    combined = torch.cat((scores, sinks), dim=-1)
    combined = combined - combined.max(dim=-1, keepdim=True).values
    probabilities = F.softmax(combined, dim=-1, dtype=combined.dtype)
    weights = F.dropout(probabilities[..., :-1], p=dropout, training=module.training).to(value.dtype)
    return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights


class V4AttentionForward:
    def forward(self, hidden_states, position_embeddings, position_ids, attention_mask, cache=None, **kwargs):
        angles = position_embeddings[self.rope_layer_type]
        q_low = self.q_a_norm(self.q_a_proj(hidden_states))
        q = self.q_b_norm(self.q_b_proj(q_low).unflatten(-1, (self.num_heads, self.head_dim)))
        query = _rotate(q, angles).transpose(1, 2)
        kv = _rotate(self.kv_norm(self.kv_proj(hidden_states)), angles).unsqueeze(1)
        if cache is not None:
            kv, _ = cache.update(kv, kv, self.layer_idx)
        mask = attention_mask["sliding_attention"]
        if self.layer_type != "sliding_attention":
            extra, allowed = self.compressor(hidden_states, q_low, position_ids, attention_mask["compression"], cache)
            kv = torch.cat((kv, extra), dim=-2)
            bias = torch.zeros_like(allowed, dtype=mask.dtype).masked_fill(~allowed, float("-inf"))
            mask = torch.cat((mask, bias[:, None]), dim=-1)
        attend = self.get_attention()
        context, weights = attend(
            self,
            query,
            kv,
            kv,
            mask,
            scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
            s_aux=self.sinks,
            **kwargs,
        )
        grouped = _rotate(context, angles, inverse=True).reshape(*hidden_states.shape[:2], self.config.o_groups, -1)
        return self.o_b_proj(self.o_a_proj(grouped).flatten(-2)), weights


class V4LayerForward:
    def forward(
        self,
        hidden_states,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        position_embeddings=None,
        **kwargs,
    ):
        post, mix, branch = self.attn_hc(hidden_states)
        attn, _ = self.self_attn(
            hidden_states=self.input_layernorm(branch),
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
        hidden_states = self.attn_hc.combine(hidden_states, attn, post, mix)
        post, mix, branch = self.ffn_hc(hidden_states)
        feed = self.mlp(self.post_attention_layernorm(branch), input_ids)
        return self.ffn_hc.combine(hidden_states, feed, post, mix)
