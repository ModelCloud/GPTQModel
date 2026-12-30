# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MPT ALiBi attention and residual blocks shared by the native and packed decoders."""

import torch
from torch import nn
from torch.nn import functional as F


def build_mpt_alibi_tensor(num_heads, sequence_length, alibi_bias_max=8, device=None, *, row_lengths=None):
    size = 2 ** ((num_heads - 1).bit_length())
    slopes = torch.exp2(-torch.arange(1, size + 1, dtype=torch.float32, device=device) * (alibi_bias_max / size))
    if size != num_heads:
        slopes = torch.cat((slopes[1::2], slopes[::2]))[:num_heads]
    positions = torch.arange(1 - sequence_length, 1, device=device)
    if row_lengths is not None:
        # Paged batches pad the physical KV on the right. Anchor each request's
        # final key at zero, as in its independent single-request forward.
        shifts = sequence_length - torch.as_tensor(row_lengths, device=device)
        positions = positions + shifts[:, None, None, None]
    return slopes[:, None, None] * positions


class MptAttn(nn.Module):
    def __init__(self, config, layer_idx=None, *, linear=nn.Linear):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_heads = config.attn_heads
        self.head_dim = config.d_model // self.attn_heads
        is_multiquery = getattr(config.attn_config, "attn_type", None) == "multiquery_attention"
        self.key_value_heads = 1 if is_multiquery else self.attn_heads
        self.qkv_sizes = (config.d_model, self.key_value_heads * self.head_dim, self.key_value_heads * self.head_dim)
        scale = config.attn_config.softmax_scale
        self.softmax_scale = self.head_dim**-0.5 if scale is None else scale
        self.clip_qkv = config.attn_config.clip_qkv
        self.attn_dropout_p = config.attn_config.attn_pdrop
        use_bias = not getattr(config, "no_bias", True)
        self.fused_qkv = linear(config.d_model, sum(self.qkv_sizes), bias=use_bias)
        self.out = linear(config.d_model, config.d_model, bias=use_bias)

    def forward(self, hidden_states, position_bias, cache=None, attention_mask=None, **kwargs):
        packed = self.fused_qkv(hidden_states)
        if self.clip_qkv is not None:
            packed = packed.clamp(-self.clip_qkv, self.clip_qkv)
        q, k, v = (
            part.unflatten(-1, (-1, self.head_dim)).transpose(1, 2) for part in packed.split(self.qkv_sizes, dim=-1)
        )
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        scores = (q @ k.transpose(-1, -2)) * self.softmax_scale
        if position_bias is not None:
            scores = scores + position_bias[..., -k.size(-2) :]
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask.bool(), torch.finfo(scores.dtype).min)
        weights = F.dropout(scores.softmax(-1, dtype=torch.float32).to(v.dtype), self.attn_dropout_p, self.training)
        return self.out((weights @ v).transpose(1, 2).reshape_as(hidden_states)), weights


class MptMLP(nn.Module):
    def __init__(self, config, *, linear=nn.Linear):
        super().__init__()
        width = config.d_model * getattr(config, "expansion_ratio", 4)
        use_bias = not getattr(config, "no_bias", True)
        self.up = linear(config.d_model, width, bias=use_bias)
        self.act = nn.GELU()
        self.down = linear(width, config.d_model, bias=use_bias)
        self.dropout = getattr(config, "resid_pdrop", 0.0)

    def forward(self, hidden_states, residual):
        return residual + F.dropout(self.down(self.act(self.up(hidden_states))), self.dropout, self.training)


class MptBlock(nn.Module):
    def __init__(self, config, layer_idx=None, *, linear=nn.Linear):
        super().__init__()
        self.norm_1 = nn.LayerNorm(config.d_model, bias=False, eps=config.layer_norm_epsilon)
        self.self_attn = MptAttn(config, layer_idx, linear=linear)
        self.norm_2 = nn.LayerNorm(config.d_model, bias=False, eps=config.layer_norm_epsilon)
        self.mlp = MptMLP(config, linear=linear)
        self.resid_attn_dropout = nn.Dropout(getattr(config, "resid_pdrop", 0.0))

    def forward(self, hidden_states, position_bias, attention_mask, layer_past=None, **kwargs):
        attended, _ = self.self_attn(
            self.norm_1(hidden_states), position_bias, cache=layer_past, attention_mask=attention_mask
        )
        residual = hidden_states + self.resid_attn_dropout(attended)
        return self.mlp(self.norm_2(residual), residual)
