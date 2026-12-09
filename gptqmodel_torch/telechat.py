# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone TeleChat with fused per-head KV, dynamic rotary, and packed projections."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .falcon import _Transformer
from .llama import (
    _Attention,
    _positive_float,
    _positive_int,
    _RMSNorm,
    _StandaloneDecoder,
    packed_group_size,
    packed_linear,
)
from .llama_layers import GatedMLP
from .nn import rotary_cos_sin


def telechat_rotary(positions, head_dim, theta, base_length, training_length, bf16):
    length = (positions[..., -1:] + 1).clamp_min(training_length).double()
    expansion = torch.exp2((length / base_length + 1).log2().ceil()).sub(1).clamp_min(1)
    base = (theta * expansion.pow(head_dim / (head_dim - 2))).float()
    power = torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim
    cos, sin = rotary_cos_sin(positions, base.pow(power).reciprocal().unsqueeze(-2), torch.float16)
    amplitude = (1 + 0.1 * (length / training_length).log()).float().unsqueeze(-1)
    dtype = torch.bfloat16 if bf16 else torch.float16
    return tuple((table.float() * amplitude).half().to(dtype) for table in (cos, sin))


class _TelechatAttention(_Attention):
    output_projection_name = "dense"

    def __init__(self, cfg, index, head_dim, group):
        nn.Module.__init__(self)
        self.index, self.head_dim = index, head_dim
        width = cfg["hidden_size"]
        kv_heads = cfg["num_key_value_heads"]
        self.repeats = cfg["num_attention_heads"] // kv_heads
        self.scale = None
        self.per_head_qk_norm = False
        self.query = packed_linear(cfg, width, width, group, False)
        self.key_value = packed_linear(cfg, width, 2 * kv_heads * head_dim, group, False)
        self.dense = packed_linear(cfg, width, width, group, True)

    def project_qkv(self, hidden):
        key, value = self.key_value(hidden).unflatten(-1, (-1, 2 * self.head_dim)).chunk(2, dim=-1)
        return self.query(hidden), key.flatten(-2), value.flatten(-2)

    def position_qk(self, q, k, rotations):
        rotated_q, rotated_k = super().position_qk(q, k, rotations)
        return rotated_q.to(q.dtype), rotated_k.to(k.dtype)


class _FeedForward(GatedMLP):
    def forward(self, hidden):
        return super().forward(hidden, F.silu)


class _TelechatLayer(nn.Module):
    def __init__(self, cfg, index, head_dim, group):
        super().__init__()
        width, eps = cfg["hidden_size"], cfg["layer_norm_epsilon"]
        self.input_layernorm = _RMSNorm(width, eps)
        self.post_attention_layernorm = _RMSNorm(width, eps)
        self.self_attention = _TelechatAttention(cfg, index, head_dim, group)
        self.mlp = _FeedForward(
            width, cfg["ffn_hidden_size"], bias=False, down_bias=True, linear=partial(packed_linear, cfg, group_size=group)
        )
        self.post_norm_residual = cfg["apply_residual_connection_post_layernorm"]

    def forward(self, hidden, rotations, mask, cache):
        normalized = self.input_layernorm(hidden)
        hidden = (normalized if self.post_norm_residual else hidden) + self.self_attention(normalized, rotations, mask, cache)
        normalized = self.post_attention_layernorm(hidden)
        return (normalized if self.post_norm_residual else hidden) + self.mlp(normalized)


class StandaloneTelechat(_StandaloneDecoder):
    family = "telechat"
    tied_embedding_key = "transformer.word_embeddings.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None, [], ["TelechatForCausalLM"], ["Telechat2ForCausalLM"], ["TeleChat2ForCausalLM"],
        ):
            raise ValueError("Expected a TeleChat causal language model")
        cfg = self.config = {
            "layer_norm_epsilon": 1e-5,
            "training_seqlen": 8192,
            "base_seqlen": 4096,
            "rope_theta": 10000.0,
            "apply_residual_connection_post_layernorm": False,
            **config,
        }
        layers = _positive_int(config.get("n_layer", config.get("num_hidden_layers")), "n_layer")
        heads = _positive_int(config.get("n_head", config.get("num_attention_heads")), "n_head")
        width = _positive_int(config.get("n_embed", config.get("hidden_size")), "hidden_size")
        vocab = _positive_int(config.get("vocab_size"), "vocab_size")
        kv_heads = _positive_int(config.get("num_key_value_heads") or heads, "num_key_value_heads")
        self.head_dim = width // heads
        if heads % kv_heads or width % heads or self.head_dim <= 2 or self.head_dim % 2:
            raise ValueError("Invalid TeleChat grouped attention geometry")
        for name in ("training_seqlen", "base_seqlen", "ffn_hidden_size"):
            _positive_int(cfg[name], name)
        _positive_float(cfg["rope_theta"], "rope_theta")
        eps = _positive_float(cfg["layer_norm_epsilon"], "layer_norm_epsilon")
        policy = cfg.get("telechat_rope_policy") or ("modern" if "rope_theta" in config else "legacy")
        if policy not in ("modern", "legacy"):
            raise ValueError("Invalid TeleChat rotary policy")
        precision = cfg.get("telechat_rope_precision") or (
            str(cfg.get("dtype", cfg.get("torch_dtype", "float16"))).removeprefix("torch.")
            if policy == "modern" else "float16"
        )
        self.bf16_rotary = precision == "bfloat16"
        cfg.update(hidden_size=width, num_attention_heads=heads, num_key_value_heads=kv_heads, num_hidden_layers=layers)
        group = packed_group_size(cfg)
        self.transformer = _Transformer()
        self.transformer.word_embeddings = nn.Embedding(vocab, width)
        self.transformer.word_embeddings_layernorm = _RMSNorm(width, eps) if cfg.get("embed_layernorm") else nn.Identity()
        self.transformer.h = nn.ModuleList(_TelechatLayer(cfg, i, self.head_dim, group) for i in range(layers))
        self.transformer.ln_f = _RMSNorm(width, eps)
        self.lm_head = nn.Linear(width, vocab, bias=False)
        self.layer_windows = (None,) * layers
        self.window = None
        self.mixed_windows = False
        self.tie_weights()
        self.eval()

    @property
    def model(self):
        return self.transformer

    def prepare_embeddings(self, hidden):
        return self.transformer.word_embeddings_layernorm(hidden)

    def rotary_embeddings(self, position_ids, dtype):
        cfg = self.config
        return tuple(table.unsqueeze(1) for table in telechat_rotary(
            position_ids, self.head_dim, cfg["rope_theta"], cfg["base_seqlen"], cfg["training_seqlen"], self.bf16_rotary,
        ))

    def continuous_dispatch(self, **kwargs):
        dispatch = super().continuous_dispatch(**kwargs)
        dispatch.full_prefill = True
        return dispatch
