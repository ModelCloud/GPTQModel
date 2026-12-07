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
from .nn import apply_rotary


class _GemmaNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, hidden):
        values = hidden.float()
        normalized = values * (values.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return (normalized * (1 + self.weight.float())).to(hidden.dtype)


class _GemmaAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.scale = config.get("query_pre_attn_scalar", head_dim) ** -0.5
        self.softcap = config.get("attn_logit_softcapping")

    def forward(self, x, rotations, mask, cache):
        shape = (*x.shape[:2], -1, self.head_dim)
        q = apply_rotary(self.q_proj(x).reshape(shape).transpose(1, 2), *rotations)
        k = apply_rotary(self.k_proj(x).reshape(shape).transpose(1, 2), *rotations)
        v = self.v_proj(x).reshape(shape).transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        if self.repeats != 1:
            k = k.repeat_interleave(self.repeats, dim=1)
            v = v.repeat_interleave(self.repeats, dim=1)
        scores = (q @ k.transpose(-1, -2)) * self.scale
        if self.softcap is not None:
            scores = (scores / self.softcap).tanh() * self.softcap
        if mask is None and x.size(1) > 1:
            mask = torch.ones(scores.shape[-2:], device=x.device, dtype=torch.bool).tril()
        if mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            else:
                scores = scores + mask
        weights = scores.softmax(-1, dtype=torch.float32).to(v.dtype)
        out = weights @ v
        return self.o_proj(out.transpose(1, 2).reshape(*x.shape[:2], -1))


class _GemmaMLP(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        if config["model_type"] == "gemma2":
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
        title = self.family.capitalize()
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
            config.get("num_key_value_heads", 4 if self.family == "gemma2" else 16), "num_key_value_heads"
        )
        self.head_dim = _positive_int(config.get("head_dim", 256), "head_dim")
        _positive_int(config.get("vocab_size"), "vocab_size")
        _positive_int(config.get("intermediate_size"), "intermediate_size")
        eps = _positive_float(config.get("rms_norm_eps", 1e-6), "rms_norm_eps")
        if heads % kv or self.head_dim % 2:
            raise ValueError("Invalid Gemma query/KV head configuration")
        self.rope = _rope_config(config)
        if self.rope["type"] != "default":
            raise ValueError("Standalone Gemma supports fixed default rotary frequencies")
        config.setdefault("tie_word_embeddings", True)
        if self.family == "gemma2":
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
        self.config = config
        self.mixed_windows = len(set(self.layer_windows)) > 1
        self.window = None if self.mixed_windows else self.layer_windows[0]
        group = packed_group_size(config)
        self.embed_scale = math.sqrt(width)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config["vocab_size"], width)
        self.model.layers = nn.ModuleList(
            self.layer_class(config, i, heads, kv, self.head_dim, group) for i in range(layers)
        )
        self.model.norm = _GemmaNorm(width, eps)
        self.lm_head = nn.Linear(width, config["vocab_size"], bias=False)
        self.tie_weights()
        self.eval()

    def embed(self, input_ids):
        values = self.model.embed_tokens(input_ids)
        return values * values.new_tensor(self.embed_scale)

    def project_logits(self, hidden):
        logits = self.lm_head(hidden)
        cap = self.config.get("final_logit_softcapping")
        return logits if cap is None else (logits / cap).tanh() * cap


class StandaloneGemma2(StandaloneGemma):
    family = "gemma2"
    layer_class = _Gemma2Layer
