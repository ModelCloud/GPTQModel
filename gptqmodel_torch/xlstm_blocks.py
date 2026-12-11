# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The xLSTM matrix-memory and feed-forward blocks shared by both inference paths."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Norm(nn.Module):
    def __init__(self, size, config, heads=1, center=False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.bias = nn.Parameter(torch.zeros(size)) if config.use_bias else None
        self.eps = config.norm_eps
        self.heads = heads
        self.center = center
        self.upcast = config.norm_reduction_force_float32

    def forward(self, x):
        y = x.float() if self.upcast else x
        y = y.unflatten(-1, (self.heads, -1))
        if self.center:
            y = y - y.mean(-1, keepdim=True)
        y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)).flatten(-2).to(x.dtype) * self.weight
        return y if self.bias is None else y + self.bias


def soft_cap(x, limit):
    return (x / limit).tanh() * limit if limit else x


class MatrixMemory(nn.Module):
    def __init__(self, config, linear=nn.Linear):
        super().__init__()
        d = config.embedding_dim
        self.heads = config.heads
        self.qk = int(d * config.qk_dim_factor)
        self.values = int(d * config.v_dim_factor)
        self.limit = config.gate_soft_cap
        self.eps = config.eps
        self.fused = config.weight_mode == "fused"
        if self.fused:
            self.fused_qkv_opreact = linear(d, 2 * (self.qk + self.values), bias=config.use_bias)
            self.ifgate_preact = nn.Linear(d, 2 * self.heads, bias=True)
        else:
            self.q = linear(d, self.qk, bias=config.use_bias)
            self.k = linear(d, self.qk, bias=config.use_bias)
            self.v = linear(d, self.values, bias=config.use_bias)
            self.ogate_preact = linear(d, self.values, bias=config.use_bias)
            self.igate_preact = nn.Linear(d, self.heads, bias=True)
            self.fgate_preact = nn.Linear(d, self.heads, bias=True)
        self.multihead_norm = Norm(self.values, config, self.heads, center=True)
        self.out_proj = linear(self.values, d, bias=config.use_bias)

    def forward(self, x, state):
        if self.fused:
            q, k, v, o = self.fused_qkv_opreact(x).split((self.qk, self.qk, self.values, self.values), -1)
            i, f = self.ifgate_preact(x).chunk(2, dim=-1)
        else:
            q, k, v, o = self.q(x), self.k(x), self.v(x), self.ogate_preact(x)
            i, f = self.igate_preact(x), self.fgate_preact(x)
        q, k, v = (t.float().unflatten(-1, (self.heads, -1)) for t in (q, k, v))
        i = soft_cap(i, self.limit).float()
        f = F.logsigmoid(soft_cap(f, self.limit).float())
        if state is None:
            batch = x.shape[0]
            mat = q.new_zeros(batch, self.heads, q.shape[-1], v.shape[-1])
            normalizer = q.new_zeros(batch, self.heads, q.shape[-1])
            scale = q.new_zeros(batch, self.heads, 1)
        else:
            mat, normalizer, scale = state
        output = []
        for qi, ki, vi, ig, fg in zip(q.unbind(1), k.unbind(1), v.unbind(1), i.unbind(1), f.unbind(1)):
            forgotten = scale + fg.unsqueeze(-1)
            scale = torch.maximum(forgotten, ig.unsqueeze(-1))
            a, b = (forgotten - scale).exp(), (ig.unsqueeze(-1) - scale).exp()
            mat = mat * a.unsqueeze(-1) + (ki * b).unsqueeze(-1) * vi.unsqueeze(-2)
            normalizer = normalizer * a + ki * b
            query = qi * (qi.shape[-1] ** -0.5)
            numerator = (query.unsqueeze(-2) @ mat).squeeze(-2)
            divisor = torch.maximum((query * normalizer).sum(-1, keepdim=True).abs(), (-scale).exp())
            output.append(numerator / (divisor + self.eps))
        y = torch.stack(output, 1).flatten(-2).to(x.dtype)
        return self.out_proj(self.multihead_norm(y) * o.sigmoid()), (mat, normalizer, scale)


class FeedForward(nn.Module):
    def __init__(self, config, linear=nn.Linear):
        super().__init__()
        d = config.embedding_dim
        multiple = config.ffn_round_up_to_multiple_of
        inner = multiple * math.ceil(config.ffn_proj_factor * d / multiple)
        self.fused = config.weight_mode == "fused"
        if self.fused:
            self.proj_up_gate_z = linear(d, 2 * inner, bias=config.use_bias)
        else:
            self.proj_up_gate = linear(d, inner, bias=config.use_bias)
            self.proj_up = linear(d, inner, bias=config.use_bias)
        self.proj_down = linear(inner, d, bias=config.use_bias)

    def forward(self, x):
        if self.fused:
            gate, value = self.proj_up_gate_z(x).chunk(2, -1)
        else:
            gate, value = self.proj_up_gate(x), self.proj_up(x)
        return self.proj_down(F.silu(gate) * value)


class xLSTMBlock(nn.Module):
    def __init__(self, config, linear=nn.Linear):
        super().__init__()
        self.norm_mlstm = Norm(config.embedding_dim, config)
        self.mlstm_layer = MatrixMemory(config, linear)
        self.norm_ffn = Norm(config.embedding_dim, config)
        self.ffn = FeedForward(config, linear)

    def forward(self, x, state=None, **kwargs):
        y, state = self.mlstm_layer(self.norm_mlstm(x), state)
        x = x + y
        return x + self.ffn(self.norm_ffn(x)), state
