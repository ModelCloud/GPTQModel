# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone packed GPT-NeoX causal decoder."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear
from .llama_layers import TwoProjectionMLP
from .nn import apply_rotary_prefix


class _Attention(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        width = config["hidden_size"]
        self.head_width = width // config["num_attention_heads"]
        self.index = index
        if config["model_type"] == "gpt_neox_japanese" and index == config["num_hidden_layers"] - 1:
            self.dense_bias = nn.Parameter(torch.zeros(width))
        bias = config.get("attention_bias", True)
        self.query_key_value = packed_linear(config, width, 3 * width, group, bias)
        self.dense = packed_linear(config, width, width, group, bias)

    def normalize_qk(self, query, key):
        return query, key

    def forward(self, hidden, rotations, mask, cache):
        batch, length, width = hidden.shape
        # NeoX stores Q, K and V consecutively within each attention head.
        packed = self.query_key_value(hidden).reshape(batch, length, -1, 3 * self.head_width)
        query, key, value = packed.transpose(1, 2).chunk(3, dim=-1)
        query, key = self.normalize_qk(query, key)
        query, key = apply_rotary_prefix(query, *rotations), apply_rotary_prefix(key, *rotations)
        if cache is not None:
            key, value = cache.update(key, value, self.index)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            is_causal=mask is None and length > 1,
        )
        output = self.dense(attended.transpose(1, 2).reshape(batch, length, width))
        return output + self.dense_bias if hasattr(self, "dense_bias") else output


class _MLP(TwoProjectionMLP):
    up_name = "dense_h_to_4h"
    down_name = "dense_4h_to_h"

    def __init__(self, config, group):
        super().__init__(
            config["hidden_size"], config["intermediate_size"], bias=config["model_type"] != "gpt_neox_japanese",
            linear=partial(packed_linear, config, group_size=group),
        )
        self.act_fn = ACT2FN[config.get("hidden_act", "gelu")]


class _Layer(nn.Module):
    attention_name = "attention"
    attention_class = _Attention

    def __init__(self, config, index, group):
        super().__init__()
        self.parallel = config.get("use_parallel_residual", True)
        width = config["hidden_size"]
        eps = config.get("layer_norm_eps", 1e-5)
        self.input_layernorm = nn.LayerNorm(width, eps=eps)
        self.post_attention_layernorm = nn.LayerNorm(width, eps=eps)
        self.add_module(self.attention_name, self.attention_class(config, index, group))
        self.mlp = _MLP(config, group)

    def forward(self, hidden, rotations, mask, cache):
        attention = getattr(self, self.attention_name)(self.input_layernorm(hidden), rotations, mask, cache)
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
    architecture = "GPTNeoXForCausalLM"
    tied_embedding_key = "gpt_neox.embed_in.weight"
    tied_head_key = "embed_out.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            [self.architecture],
        ):
            raise ValueError(f"Expected a {self.architecture} checkpoint")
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
        self.add_module(self.family, _Backbone())
        self.model.embed_in = nn.Embedding(config["vocab_size"], width)
        self.model.layers = nn.ModuleList(_Layer(config, i, group) for i in range(len(self.layer_windows)))
        self.model.final_layer_norm = nn.LayerNorm(width, eps=eps)
        self.embed_out = nn.Linear(width, config["vocab_size"], bias=False)
        self.tie_weights()
        self.eval()

    @property
    def model(self):
        return getattr(self, self.family)

    @property
    def lm_head(self):
        return self.embed_out


class StandaloneGPTNeoXJapanese(StandaloneGPTNeoX):
    family = "gpt_neox_japanese"
    architecture = "GPTNeoXJapaneseForCausalLM"
    tied_embedding_key = "gpt_neox_japanese.embed_in.weight"

    def __init__(self, config):
        width = _positive_int(config.get("hidden_size", 2560), "hidden_size")
        multiple = _positive_int(config.get("intermediate_multiple_size", 4), "intermediate_multiple_size")
        super().__init__({
            "hidden_size": width, "num_hidden_layers": 32, "num_attention_heads": 32, "vocab_size": 32000,
            "tie_word_embeddings": True, "attention_bias": False, "rotary_pct": 1.0, **config,
            "intermediate_size": width * multiple, "use_parallel_residual": False,
        })
