# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
# Copyright 2024 OpenBMB. Adapted for Transformers 5 by ModelCloud.ai, 2026.
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM rotary, feedforward and routing modules shared by both runtimes."""

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .mixtral import apply_experts, select_expert_scores
from .nn import apply_rotary, rotary_cos_sin


class MiniCPMRotaryEmbedding(nn.Module):
    def __init__(self, config, *, longrope_scale_positions=False):
        super().__init__()
        self.config = config
        self.longrope_scale_positions = longrope_scale_positions

    @torch.no_grad()
    def forward(self, x, position_ids, seq_len=None, *, dtype=None):
        # Dynamic NTK keys on cached + current length, which the model passes; uncached callers use the window.
        seq_len = position_ids.shape[-1] if seq_len is None else seq_len
        config = self.config
        params = config.rope_parameters
        base = params["rope_theta"]
        positions = position_ids.float()
        dtype = x.dtype if dtype is None else dtype
        kind = params["rope_type"]
        ext_factors = None
        attention_factor = 1.0
        if kind == "linear":
            positions = positions / params["factor"]
        elif kind == "dynamic":
            if seq_len > config.max_position_embeddings:
                factor = params["factor"]
                base *= (factor * seq_len / config.max_position_embeddings - (factor - 1)) ** (
                    config.head_dim / (config.head_dim - 2)
                )
        elif kind == "longrope":
            # MiniCPM4/4.1 select factors by the full context length, exactly
            # like the source `MiniCPMLongRoPE` cache fill.
            ext_factors = params[
                "long_factor" if seq_len > params["original_max_position_embeddings"] else "short_factor"
            ]
            attention_factor = params["attention_factor"]
        with torch.autocast(device_type=x.device.type, enabled=False):
            inv_freq = 1.0 / (base ** (torch.arange(0, config.head_dim, 2, device=x.device).float() / config.head_dim))
            position_scale = None
            if ext_factors is not None:
                factors = torch.tensor(ext_factors, device=x.device, dtype=torch.float32)
                if self.longrope_scale_positions:
                    # MiniCPM3 scales positions before multiplying by inverse frequency.
                    position_scale = factors.reciprocal()
                else:
                    inv_freq = inv_freq / factors
            cos, sin = rotary_cos_sin(positions, inv_freq, dtype, attention_factor, position_scale=position_scale)
            return cos.unsqueeze(1), sin.unsqueeze(1)


def _rotate(x, cos, sin):
    return apply_rotary(x.float(), cos, sin).to(x.dtype)


def _column_parallel(module, x, tp):
    return torch.cat([F.linear(x, w) for w in module.weight.chunk(tp, dim=0)], dim=-1)


def _row_parallel(module, x, tp):
    return sum(F.linear(part, w) for part, w in zip(x.chunk(tp, dim=-1), module.weight.chunk(tp, dim=1)))


class MiniCPMMLP(nn.Module):
    def __init__(self, config, expert=False, *, linear=nn.Linear):
        super().__init__()
        self.config = config
        self.names = ("w1", "w3", "w2") if expert else ("gate", "up", "down")
        for name in self.names[:2]:
            setattr(self, name, linear(config.hidden_size, config.intermediate_size, bias=False))
        setattr(self, self.names[2], linear(config.intermediate_size, config.hidden_size, bias=False))
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        gate, up, down = [getattr(self, name) for name in self.names]
        tp = self.config.pretraining_tp
        if tp > 1:
            return _row_parallel(down, self.act_fn(_column_parallel(gate, x, tp)) * _column_parallel(up, x, tp), tp)
        return down(self.act_fn(gate(x)) * up(x))


class _AuxiliaryLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, loss):
        ctx.dtype = loss.dtype
        ctx.required = loss.requires_grad
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad, torch.ones((), dtype=ctx.dtype, device=grad.device) if ctx.required else None


class MiniCPMMoE(nn.Module):
    def __init__(self, config, *, linear=nn.Linear):
        super().__init__()
        self.config = config
        self.num_experts = config.experts
        self.num_experts_per_tok = config.experts_per_token
        self.experts = nn.ModuleList(
            [MiniCPMMLP(config, expert=True, linear=linear) for _ in range(config.experts)]
        )
        self.router = nn.Linear(config.hidden_size, config.experts, bias=False)

    def forward(self, hidden_states):
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, shape[-1])
        scores = F.softmax(self.router(x), dim=-1, dtype=torch.float32)
        weights, indices = select_expert_scores(
            scores, None, self.num_experts_per_tok, normalize=True, stable=False,
        )
        # Training sums the weighted routing slots together. Inference keeps
        # the reference's incremental reduction in expert order.
        output = apply_experts(
            x, self.experts, indices, weights.to(x.dtype),
            reduction="slot_sum" if self.training else "index_add",
        )
        if self.training:
            load = indices.reshape(-1).bincount(minlength=self.config.experts) / indices.numel()
            loss = self.config.experts * (scores.mean(0) * load).sum()
            output = _AuxiliaryLoss.apply(output, loss)
        return output.view(shape)
