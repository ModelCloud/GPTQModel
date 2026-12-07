# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Differential attention maps shared by dense and packed DiffLlama models."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import repeat_kv


class DifferentialMaps:
    def initialize_lambda(self, layer_idx, lambda_std_dev):
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
        for name in ("lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"):
            setattr(self, name, nn.Parameter(torch.randn(self.head_dim) * lambda_std_dev))

    def differential_context(self, q, k, v, attention_mask, *, groups, eps, implementation):
        k = repeat_kv(k, groups)
        v = repeat_kv(v, groups)
        scale = (
            (self.lambda_q1.float() * self.lambda_k1.float()).sum().exp()
            - (self.lambda_q2.float() * self.lambda_k2.float()).sum().exp()
        ).to(q.dtype) + self.lambda_init
        values = torch.cat(v.chunk(2, dim=1), dim=-1)
        if implementation == "sdpa":
            # Both maps use the same two value heads. Dispatch each to SDPA so
            # long prefills can use a memory-efficient kernel.
            q1, q2 = q.chunk(2, dim=1)
            k1, k2 = k.chunk(2, dim=1)
            causal = attention_mask is None and q.shape[2] > 1
            p = self.attention_dropout if self.training else 0.0
            context = F.scaled_dot_product_attention(
                q1, k1, values, attn_mask=attention_mask, dropout_p=p, is_causal=causal
            )
            context -= scale * F.scaled_dot_product_attention(
                q2, k2, values, attn_mask=attention_mask, dropout_p=p, is_causal=causal
            )
            probs = None
        else:
            context, probs = self._eager_maps(q, k, values, scale, attention_mask)
        context = F.rms_norm(context.float(), (2 * self.head_dim,), eps=eps).to(q.dtype)
        return context * (1 - self.lambda_init), probs

    def _eager_maps(self, q, k, values, scale, attention_mask):
        length = q.shape[2]
        scores = (q @ k.transpose(-2, -1)) * self.scaling
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attention_mask, float("-inf"))
            else:
                scores = scores + attention_mask
        elif length > 1:
            causal = torch.ones((length, k.shape[2]), device=q.device, dtype=torch.bool).tril(k.shape[2] - length)
            scores = scores.masked_fill(~causal, float("-inf"))
        probs = scores.float().softmax(-1).nan_to_num().to(q.dtype)
        probs = F.dropout(probs, p=self.attention_dropout, training=self.training)
        first, second = probs.chunk(2, dim=1)
        return (first - scale * second) @ values, probs
