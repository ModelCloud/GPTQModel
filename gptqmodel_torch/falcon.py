# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Falcon and historical RefinedWeb causal decoders."""

import torch
from torch import nn
from torch.nn import functional as F

from .bloom import _Transformer, alibi_slopes
from .dense_decoder_config import falcon_config
from .llama import _rope_config, _StandaloneDecoder, packed_group_size, packed_linear
from .nn import apply_rotary


def _alibi_mask(mask, slopes, batch, length, keys, dtype, scale):
    if mask is None:
        positions = torch.arange(keys, device=slopes.device)
        visible = positions <= positions[-length:, None]
    else:
        visible = mask
        allowed = mask if mask.dtype == torch.bool else mask > torch.finfo(mask.dtype).min / 2
        columns = allowed[..., -1, :]
        if mask.ndim == 4:
            columns = columns.any(1)
        positions = (columns.long().cumsum(-1) - 1) * columns
    positions = positions.expand(batch, -1)
    bias = (positions[:, None, :] * slopes[None, :, None]).to(dtype)[:, :, None, :] * scale
    if visible.dtype == torch.bool:
        return bias.masked_fill(~visible, torch.finfo(dtype).min)
    return bias + visible


class _Attention(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        width = config["hidden_size"]
        self.index = index
        self.kv_heads = config["kv_heads"]
        self.head_dim = width // config["num_attention_heads"]
        self.group_size = config["num_attention_heads"] // self.kv_heads
        self.alibi = config["alibi"]
        self.query_key_value = packed_linear(
            config, width, (config["num_attention_heads"] + 2 * self.kv_heads) * self.head_dim, group, config["bias"]
        )
        self.dense = packed_linear(config, width, width, group, config["bias"])

    def forward(self, x, positions, mask, cache):
        grouped = self.query_key_value(x).unflatten(-1, (self.kv_heads, self.group_size + 2, self.head_dim))
        q = grouped[..., : self.group_size, :].flatten(2, 3).transpose(1, 2)
        k, v = (grouped[..., i, :].transpose(1, 2) for i in (-2, -1))
        if not self.alibi:
            q, k = apply_rotary(q, *positions), apply_rotary(k, *positions)
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        if self.alibi:
            mask = _alibi_mask(mask, positions, x.size(0), x.size(1), k.size(2), x.dtype, self.head_dim**-0.5)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None and x.size(1) > 1, enable_gqa=self.group_size != 1
        )
        return self.dense(y.transpose(1, 2).reshape_as(x))


class _MLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner = config["hidden_size"], config["ffn_hidden_size"]
        self.dense_h_to_4h = packed_linear(config, width, inner, group, config["bias"])
        self.dense_4h_to_h = packed_linear(config, inner, width, group, config["bias"])
        activations = {"gelu": F.gelu, "relu": F.relu, "silu": F.silu}
        if config["activation"] not in activations:
            raise ValueError(f"Unsupported Falcon activation {config['activation']!r}")
        self.activation = activations[config["activation"]]

    def forward(self, x):
        return self.dense_4h_to_h(self.activation(self.dense_h_to_4h(x)))


class _Layer(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.parallel = config["new_decoder_architecture"] or config["parallel_attn"]
        norm = (config["hidden_size"], config["layer_norm_epsilon"])
        self.dual_norm = config["dual_norm"]
        if self.dual_norm:
            self.ln_attn = nn.LayerNorm(*norm)
            self.ln_mlp = nn.LayerNorm(*norm)
        else:
            self.input_layernorm = nn.LayerNorm(*norm)
            if not config["parallel_attn"]:
                self.post_attention_layernorm = nn.LayerNorm(*norm)
        self.self_attention = _Attention(config, index, group)
        self.mlp = _MLP(config, group)

    def forward(self, x, positions, mask, cache):
        normalized = self.ln_attn(x) if self.dual_norm else self.input_layernorm(x)
        attended = self.self_attention(normalized, positions, mask, cache)
        if self.parallel:
            mlp_input = self.ln_mlp(x) if self.dual_norm else normalized
            return self.mlp(mlp_input) + attended + x
        x = x + attended
        return self.mlp(self.post_attention_layernorm(x)) + x


class StandaloneFalcon(_StandaloneDecoder):
    family = "falcon"
    tied_embedding_key = "transformer.word_embeddings.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        cfg = self.config = falcon_config(config)
        width, vocab = cfg["hidden_size"], cfg["vocab_size"]
        self.head_dim = width // cfg["num_attention_heads"]
        if not cfg["alibi"]:
            if self.head_dim % 2:
                raise ValueError("Falcon rotary head dimension must be even")
            self.rope = _rope_config(cfg)
        group = packed_group_size(cfg)
        self.transformer = _Transformer()
        self.transformer.word_embeddings = nn.Embedding(vocab, width)
        self.transformer.h = nn.ModuleList(_Layer(cfg, i, group) for i in range(cfg["num_hidden_layers"]))
        self.transformer.ln_f = nn.LayerNorm(width, cfg["layer_norm_epsilon"])
        self.lm_head = nn.Linear(width, vocab, bias=False)
        self.layer_windows = (None,) * len(self.transformer.h)
        self.window = None
        self.mixed_windows = False
        self.tie_weights()
        self.eval()

    @property
    def model(self):
        return self.transformer

    def rotary_embeddings(self, position_ids, dtype):
        if self.config["alibi"]:
            return alibi_slopes(self.config["num_attention_heads"], position_ids.device)
        return super().rotary_embeddings(position_ids, dtype)
