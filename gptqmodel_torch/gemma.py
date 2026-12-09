# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Gemma and Gemma 2 causal decoders with packed projections."""

import math

import torch
from torch import nn
from torch.nn import functional as F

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


def _gemma_attention(q, k, v, mask, scale, softcap=None):
    scores = (q @ k.transpose(-1, -2)) * scale
    if softcap is not None:
        scores = (scores / softcap).tanh() * softcap
    if mask is None and q.size(-2) > 1:
        mask = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).tril()
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + mask
    weights = scores.softmax(-1, dtype=torch.float32).to(v.dtype)
    return weights @ v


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
        q = self.q_proj(x).reshape(shape).transpose(1, 2)
        k = self.k_proj(x).reshape(shape).transpose(1, 2)
        if self.layer_type is not None:
            q, k = self.q_norm(q), self.k_norm(k)
            rotations = rotations[self.layer_type]
        q = apply_rotary(q, *rotations)
        k = apply_rotary(k, *rotations)
        v = self.v_proj(x).reshape(shape).transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        if self.repeats != 1:
            k = k.repeat_interleave(self.repeats, dim=1)
            v = v.repeat_interleave(self.repeats, dim=1)
        out = _gemma_attention(q, k, v, mask, self.scale, self.softcap)
        return self.o_proj(out.transpose(1, 2).reshape(*x.shape[:2], -1))


class _GemmaMLP(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        if config["model_type"] != "gemma":
            self.activation = config.get("hidden_activation", "gelu_pytorch_tanh")
        else:
            self.activation = config.get("hidden_act", "gelu_pytorch_tanh")
            if self.activation == "gelu":
                # The original Gemma release used this spelling for tanh GELU.
                self.activation = "gelu_pytorch_tanh"
        if self.activation not in ("gelu", "gelu_pytorch_tanh", "silu"):
            raise ValueError(f"Unsupported Gemma activation {self.activation!r}")

    def forward(self, x):
        gate = self.gate_proj(x)
        if self.activation == "silu":
            gate = F.silu(gate)
        else:
            gate = F.gelu(gate, approximate="none" if self.activation == "gelu" else "tanh")
        return self.down_proj(gate * self.up_proj(x))


class _GemmaLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.self_attn = _GemmaAttention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _GemmaMLP(config, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = _GemmaNorm(width, eps)
        self.post_attention_layernorm = _GemmaNorm(width, eps)


class _Gemma2Layer(_GemmaLayer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.pre_feedforward_layernorm = _GemmaNorm(width, eps)
        self.post_feedforward_layernorm = _GemmaNorm(width, eps)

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
        width, layers = config["hidden_size"], config["num_hidden_layers"]
        heads, kv = config["num_attention_heads"], config["num_key_value_heads"]
        self.head_dim = config["head_dim"]
        eps = config["rms_norm_eps"]
        self.rope = self._rotary_config(config)
        self.config = config
        self.mixed_windows = len(set(self.layer_windows)) > 1
        self.window = None if self.mixed_windows else self.layer_windows[0]
        group = packed_group_size(config)
        self.model = nn.Module()
        self.model.embed_tokens = _GemmaEmbedding(config["vocab_size"], width)
        self.model.layers = nn.ModuleList(
            self.layer_class(config, i, heads, kv, self.head_dim, group) for i in range(layers)
        )
        self.model.norm = _GemmaNorm(width, eps)
        self.lm_head = nn.Linear(width, config["vocab_size"], bias=False)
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
