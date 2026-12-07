# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Gemma and Gemma 2 causal decoders with packed projections."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .llama import (
    _MLP,
    _Attention,
    _Layer,
    _positive_float,
    _positive_int,
    _rope_config,
    _StandaloneDecoder,
    packed_group_size,
)
from .nn import apply_rotary, rotary_cos_sin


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
        self.scale = config.get("query_pre_attn_scalar", head_dim) ** -0.5
        self.softcap = config.get("attn_logit_softcapping")
        if config["model_type"] == "gemma3_text":
            self.q_norm = _GemmaNorm(head_dim, config.get("rms_norm_eps", 1e-6))
            self.k_norm = _GemmaNorm(head_dim, config.get("rms_norm_eps", 1e-6))
            self.layer_type = config["layer_types"][index]

    def forward(self, x, rotations, mask, cache):
        shape = (*x.shape[:2], -1, self.head_dim)
        q = self.q_proj(x).reshape(shape).transpose(1, 2)
        k = self.k_proj(x).reshape(shape).transpose(1, 2)
        if hasattr(self, "q_norm"):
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
        width, eps = config["hidden_size"], config.get("rms_norm_eps", 1e-6)
        self.input_layernorm = _GemmaNorm(width, eps)
        self.post_attention_layernorm = _GemmaNorm(width, eps)


class _Gemma2Layer(_GemmaLayer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        width, eps = config["hidden_size"], config.get("rms_norm_eps", 1e-6)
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
        config = config.copy()
        title = {"gemma3_text": "Gemma3", "vaultgemma": "VaultGemma"}.get(self.family, self.family.capitalize())
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            [title + "ForCausalLM"],
        ):
            raise ValueError(f"Expected {title} dense causal LM checkpoint")
        if any(
            config.get(key)
            for key in ("use_bidirectional_attention", "mlp_bias", "is_encoder_decoder", "vision_config")
        ):
            raise ValueError(f"Unsupported {title} causal decoder configuration")
        width = _positive_int(config.get("hidden_size"), "hidden_size")
        layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
        heads = _positive_int(config.get("num_attention_heads"), "num_attention_heads")
        kv = _positive_int(
            config.get("num_key_value_heads", 16 if self.family == "gemma" else 4), "num_key_value_heads"
        )
        self.head_dim = _positive_int(config.get("head_dim", 256), "head_dim")
        _positive_int(config.get("vocab_size"), "vocab_size")
        _positive_int(config.get("intermediate_size"), "intermediate_size")
        eps = _positive_float(config.get("rms_norm_eps", 1e-6), "rms_norm_eps")
        if heads % kv or self.head_dim % 2:
            raise ValueError("Invalid Gemma query/KV head configuration")
        config.setdefault("tie_word_embeddings", True)
        if self.family != "gemma":
            config.setdefault("query_pre_attn_scalar", 256)
            config.setdefault("attn_logit_softcapping", 50.0)
            config.setdefault("final_logit_softcapping", 30.0)
            _positive_float(config["query_pre_attn_scalar"], "query_pre_attn_scalar")
            for key in ("attn_logit_softcapping", "final_logit_softcapping"):
                if config[key] is not None:
                    _positive_float(config[key], key)
            schedule = config.get("layer_types")
            if schedule is None:
                schedule = ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(layers)]
            if (
                not isinstance(schedule, (list, tuple))
                or len(schedule) != layers
                or any(v not in ("sliding_attention", "full_attention") for v in schedule)
            ):
                raise ValueError("Invalid Gemma 2 layer_types")
            window = config.get("sliding_window", 4096)
            if "sliding_attention" in schedule:
                _positive_int(window, "sliding_window")
            self.layer_windows = tuple(window if kind == "sliding_attention" else None for kind in schedule)
        else:
            self.layer_windows = (None,) * layers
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
        logits = self.lm_head(hidden)
        cap = self.config.get("final_logit_softcapping")
        return logits if cap is None else (logits / cap).tanh() * cap


class StandaloneGemma2(StandaloneGemma):
    family = "gemma2"
    layer_class = _Gemma2Layer


class StandaloneGemma3Text(StandaloneGemma2):
    family = "gemma3_text"

    def __init__(self, config):
        config = config.copy()
        config.setdefault("attn_logit_softcapping", None)
        config.setdefault("final_logit_softcapping", None)
        if config.get("layer_types") is None:
            pattern = _positive_int(config.get("sliding_window_pattern", 6), "sliding_window_pattern")
            layers = _positive_int(config.get("num_hidden_layers"), "num_hidden_layers")
            config["layer_types"] = [
                "full_attention" if (i + 1) % pattern == 0 else "sliding_attention" for i in range(layers)
            ]
        super().__init__(config)

    @staticmethod
    def _rotary_config(config):
        nested = config.get("rope_parameters") or {}
        if not isinstance(nested, dict) or nested.keys() - {"full_attention", "sliding_attention"}:
            raise ValueError("Expected Gemma 3 per-layer-type rope_parameters")
        tables = {}
        for kind in set(config["layer_types"]):
            full = kind == "full_attention"
            settings = dict(nested.get(kind) or {})
            if full and config.get("rope_scaling"):
                settings.update(config["rope_scaling"])
            scaling = settings.get("rope_type", settings.get("type", "default"))
            if scaling not in ("default", "linear") or settings.get("partial_rotary_factor", 1) != 1:
                raise ValueError("Gemma 3 requires full-head default or linear rotary scaling")
            if settings.keys() - {"type", "rope_type", "rope_theta", "factor", "partial_rotary_factor"}:
                raise ValueError("Unrecognized Gemma 3 rotary parameters")
            fallback = config.get("rope_theta", 1e6) if full else config.get("rope_local_base_freq", 1e4)
            theta = _positive_float(settings.get("rope_theta", fallback), "rope_theta")
            factor = _positive_float(settings.get("factor"), "factor") if scaling == "linear" else 1.0
            tables[kind] = (theta, factor)
        return tables

    def rotary_embeddings(self, position_ids, dtype):
        powers = torch.arange(0, self.head_dim, 2, device=position_ids.device, dtype=torch.float32) / self.head_dim
        tables = {}
        for kind, (theta, factor) in self.rope.items():
            cos, sin = rotary_cos_sin(position_ids, 1 / (theta**powers) / factor, dtype)
            tables[kind] = (cos.unsqueeze(1), sin.unsqueeze(1))
        return tables
