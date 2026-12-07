# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone packed GPT-NeoX causal decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .llama import _positive_float, _positive_int, _rotate, _StandaloneDecoder, packed_group_size, packed_linear


class _Attention(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        width = config["hidden_size"]
        self.head_width = width // config["num_attention_heads"]
        self.index = index
        bias = config.get("attention_bias", True)
        self.query_key_value = packed_linear(config, width, 3 * width, group, bias)
        self.dense = packed_linear(config, width, width, group, bias)

    def forward(self, hidden, rotations, mask, cache):
        batch, length, width = hidden.shape
        # NeoX stores Q, K and V consecutively within each attention head.
        packed = self.query_key_value(hidden).reshape(batch, length, -1, 3 * self.head_width)
        query, key, value = packed.transpose(1, 2).chunk(3, dim=-1)
        rotary_width = rotations[0].size(-1)

        def rotate_prefix(x):
            return torch.cat((_rotate(x[..., :rotary_width], *rotations), x[..., rotary_width:]), dim=-1)

        query, key = rotate_prefix(query), rotate_prefix(key)
        if cache is not None:
            key, value = cache.update(key, value, self.index)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            is_causal=mask is None and length > 1,
        )
        return self.dense(attended.transpose(1, 2).reshape(batch, length, width))


class _MLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        self.dense_h_to_4h = packed_linear(config, width, inner, group, True)
        self.dense_4h_to_h = packed_linear(config, inner, width, group, True)
        self.activation = {"gelu": F.gelu, "relu": F.relu, "silu": F.silu}[config.get("hidden_act", "gelu")]

    def forward(self, hidden):
        return self.dense_4h_to_h(self.activation(self.dense_h_to_4h(hidden)))


class _Layer(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.parallel = config.get("use_parallel_residual", True)
        width = config["hidden_size"]
        eps = config.get("layer_norm_eps", 1e-5)
        self.input_layernorm = nn.LayerNorm(width, eps=eps)
        self.post_attention_layernorm = nn.LayerNorm(width, eps=eps)
        self.attention = _Attention(config, index, group)
        self.mlp = _MLP(config, group)

    def forward(self, hidden, rotations, mask, cache):
        attention = self.attention(self.input_layernorm(hidden), rotations, mask, cache)
        if self.parallel:
            return self.mlp(self.post_attention_layernorm(hidden)) + attention + hidden
        hidden = hidden + attention
        return self.mlp(self.post_attention_layernorm(hidden)) + hidden


class _Backbone(nn.Module):
    @property
    def norm(self):
        return self.final_layer_norm

    @property
    def embed_tokens(self):
        return self.embed_in


class StandaloneGPTNeoX(_StandaloneDecoder):
    """Packed GPT-NeoX with fused per-head QKV projection and partial rotary embeddings."""

    family = "gpt_neox"
    tied_embedding_key = "gpt_neox.embed_in.weight"
    tied_head_key = "embed_out.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            ["GPTNeoXForCausalLM"],
        ):
            raise ValueError("Expected a GPTNeoXForCausalLM checkpoint")
        for name in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "vocab_size"):
            _positive_int(config.get(name), name)
        for name in ("use_parallel_residual", "attention_bias", "tie_word_embeddings"):
            if name in config and type(config[name]) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if config.get("hidden_act", "gelu") not in ("gelu", "relu", "silu"):
            raise ValueError(f"Unsupported GPT-NeoX hidden_act {config['hidden_act']!r}")
        if config.get("is_encoder_decoder") or config.get("add_cross_attention"):
            raise ValueError("GPT-NeoX requires a decoder-only checkpoint")
        eps = _positive_float(config.get("layer_norm_eps", 1e-5), "layer_norm_eps")
        width, heads = config["hidden_size"], config["num_attention_heads"]
        if width % heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        rotary = config.get("rope_parameters") or config.get("rope_scaling") or {}
        if not isinstance(rotary, dict) or rotary.get("rope_type", rotary.get("type", "default")) != "default":
            raise ValueError("Standalone GPT-NeoX supports default rotary embeddings")
        fraction = _positive_float(rotary.get("partial_rotary_factor", config.get("rotary_pct", 0.25)), "rotary_pct")
        head_width = width // heads
        self.head_dim = int(head_width * fraction)
        if fraction > 1 or 2 * ((self.head_dim + 1) // 2) > head_width:
            raise ValueError("The configured rotary width must fit in one attention head")
        self.rope = {
            "type": "default",
            "theta": _positive_float(rotary.get("rope_theta", config.get("rotary_emb_base", 10000)), "rope_theta"),
        }
        group = packed_group_size(config)
        self.config = config.copy()
        self.layer_windows = (None,) * config["num_hidden_layers"]
        self.window = None
        self.mixed_windows = False
        self.gpt_neox = _Backbone()
        self.gpt_neox.embed_in = nn.Embedding(config["vocab_size"], width)
        self.gpt_neox.layers = nn.ModuleList(_Layer(config, i, group) for i in range(len(self.layer_windows)))
        self.gpt_neox.final_layer_norm = nn.LayerNorm(width, eps=eps)
        self.embed_out = nn.Linear(width, config["vocab_size"], bias=False)
        self.tie_weights()
        self.eval()

    @property
    def model(self):
        return self.gpt_neox

    @property
    def lm_head(self):
        return self.embed_out
