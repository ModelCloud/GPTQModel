# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Gemma and Gemma 2 causal decoders with packed projections."""

import math

import torch
from torch import nn

from .activations import ACT2FN
from .gemma_config import gemma3_rotary_config, gemma3_text_config, gemma_decoder_config
from .llama import (
    _MLP,
    _Attention,
    _Layer,
    _rope_config,
    _StandaloneDecoder,
    packed_group_size,
)
from .nn import apply_rotary, rotary_cos_sin, softcap_logits


class _GemmaEmbedding(nn.Embedding):
    def forward(self, ids):
        values = super().forward(ids)
        return values * values.new_tensor(math.sqrt(self.embedding_dim))


class GemmaScaledRMSNorm(nn.Module):
    def __init__(self, width, eps, scaled=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width)) if scaled else None
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * (y.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


class _GemmaNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, hidden):
        values = hidden.float()
        normalized = values * (values.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return (normalized * (1 + self.weight.float())).to(hidden.dtype)


def _gemma_attention(q, k, v, mask, scale, softcap=None, *, causal=True, dropout=0.0):
    """Compute head-major attention with one K/V matrix per group of query heads."""
    batch, heads, queries, width = q.shape
    kv_heads, keys = k.shape[1:3]
    # Stack the query rows sharing each KV head so the matmuls do not expand K/V.
    rows = (heads // kv_heads) * queries
    q = q.reshape(batch, kv_heads, rows, width)
    scores = (q @ k.transpose(-1, -2)).reshape(batch, heads, queries, keys) * scale
    scores = softcap_logits(scores, softcap)
    if causal and mask is None and queries > 1:
        mask = torch.ones(queries, keys, device=q.device, dtype=torch.bool).tril_(keys - queries)
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + mask
    weights = scores.softmax(-1, dtype=torch.float32).to(v.dtype)
    weights = nn.functional.dropout(weights, p=dropout)
    context = weights.reshape(batch, kv_heads, rows, keys) @ v
    return context.reshape(batch, heads, queries, v.size(-1))


class _GemmaAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.scale = config["query_pre_attn_scalar"] ** -0.5
        self.softcap = config["attn_logit_softcapping"]
        self.layer_type = None
        if config["model_type"] == "gemma3_text":
            self.q_norm = _GemmaNorm(head_dim, config["rms_norm_eps"])
            self.k_norm = _GemmaNorm(head_dim, config["rms_norm_eps"])
            self.layer_type = config["layer_types"][index]

    def forward(self, x, rotations, mask, cache):
        shape = (*x.shape[:2], -1, self.head_dim)
        q = self.q(x).reshape(shape).transpose(1, 2)
        k = self.k(x).reshape(shape).transpose(1, 2)
        if self.layer_type is not None:
            q, k = self.q_norm(q), self.k_norm(k)
            rotations = rotations[self.layer_type]
        q = apply_rotary(q, *rotations)
        k = apply_rotary(k, *rotations)
        v = self.v(x).reshape(shape).transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        out = _gemma_attention(q, k, v, mask, self.scale, self.softcap)
        return self.out(out.transpose(1, 2).reshape(*x.shape[:2], -1))


class _GemmaMLP(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.act_fn = ACT2FN[config["hidden_activation"]]

    def forward(self, x):
        gate = self.act_fn(self.gate(x))
        return self.down(gate * self.up(x))


class _GemmaLayer(_Layer):
    attention_class = _GemmaAttention
    mlp_class = _GemmaMLP
    norm_class = _GemmaNorm

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.post_attention_layernorm = self.norm_class(width, self.post_norm_eps(config, eps))

    @staticmethod
    def post_norm_eps(config, eps):
        return eps


class _Gemma2Layer(_GemmaLayer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.pre_feedforward_layernorm = _GemmaNorm(width, eps)
        self.post_feedforward_layernorm = self.norm_class(width, self.post_norm_eps(config, eps))

    def forward(self, x, rotations, mask, cache):
        attended = self.self_attn(self.input_layernorm(x), rotations, mask, cache)
        x = x + self.post_attention_layernorm(attended)
        return x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))


class StandaloneGemma(_StandaloneDecoder):
    family = "gemma"
    layer_class = _GemmaLayer

    def __init__(self, config):
        nn.Module.__init__(self)
        config, self.layer_windows = gemma_decoder_config(config, self.family)
        width, layers = config["hidden_size"], config["layers_hidden"]
        heads, kv = config["attention_heads"], config["key_value_heads"]
        self.head_dim = config["head_dim"]
        eps = config["rms_norm_eps"]
        self.rope = self._rotary_config(config)
        self.config = config
        self.mixed_windows = len(set(self.layer_windows)) > 1
        self.window = None if self.mixed_windows else self.layer_windows[0]
        group = packed_group_size(config)
        self.model = nn.Module()
        self.model.token_embedding = _GemmaEmbedding(config["vocab"], width)
        self.model.layers = nn.ModuleList(
            self.layer_class(config, i, heads, kv, self.head_dim, group) for i in range(layers)
        )
        self.model.norm = _GemmaNorm(width, eps)
        self.lm_head = nn.Linear(width, config["vocab"], bias=False)
        self.tie_weights()
        self.eval()

    @staticmethod
    def _rotary_config(config):
        rope = _rope_config(config)
        if rope["type"] != "default":
            raise ValueError("Standalone Gemma supports fixed default rotary frequencies")
        return rope

    def project_logits(self, hidden):
        return softcap_logits(self.lm_head(hidden), self.config["final_logit_softcapping"])


class StandaloneGemma2(StandaloneGemma):
    family = "gemma2"
    layer_class = _Gemma2Layer


class StandaloneGemma3Text(StandaloneGemma2):
    family = "gemma3_text"

    def __init__(self, config):
        super().__init__(gemma3_text_config(config))

    _rotary_config = staticmethod(gemma3_rotary_config)

    def rotary_embeddings(self, position_ids, dtype):
        powers = torch.arange(0, self.head_dim, 2, device=position_ids.device, dtype=torch.float32) / self.head_dim
        tables = {}
        for kind, (theta, factor) in self.rope.items():
            cos, sin = rotary_cos_sin(position_ids, 1 / (theta**powers) / factor, dtype)
            tables[kind] = (cos.unsqueeze(1), sin.unsqueeze(1))
        return tables
