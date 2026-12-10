# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed BLOOM with ALiBi attention over padded and paged KV history."""

import torch
from torch import nn

from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear


def alibi_slopes(heads, device):
    power = 1 << (heads.bit_length() - 1)
    main = (2 ** (-8 / power)) ** torch.arange(1, power + 1, device=device, dtype=torch.float32)
    extra = (
        (2 ** (-4 / power)) ** torch.arange(1, 2 * (heads - power), 2, device=device, dtype=torch.float32)
        if heads > power
        else main[:0]
    )
    return torch.cat((main, extra))


class _Attention(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.index = index
        width = config["hidden_size"]
        self.heads = config["attention_heads"]
        self.head_dim = width // self.heads
        self.query_key_value = packed_linear(config, width, 3 * width, group, True)
        self.dense = packed_linear(config, width, width, group, True)

    def forward(self, x, slopes, mask, cache):
        batch, length, width = x.shape
        qkv = self.query_key_value(x).reshape(batch, length, self.heads, 3, self.head_dim)
        q, k, v = (p.transpose(1, 2) for p in qkv.unbind(3))
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        keys = k.size(2)
        if mask is None:
            positions = torch.arange(keys, device=x.device).expand(batch, -1)
            if length > 1:
                mask = positions[:1, None, :] <= positions[:1, -length:, None]
        else:
            # The last query's mask includes every visible key. Padding slots
            # do not advance the ALiBi position of subsequent tokens.
            allowed = mask if mask.dtype == torch.bool else mask > torch.finfo(mask.dtype).min / 2
            allowed = allowed[..., -1, :]
            if mask.ndim == 4:
                allowed = allowed.any(dim=1)
            allowed = allowed.expand(batch, -1)
            positions = (allowed.long().cumsum(-1) - 1) * allowed
        bias = (slopes[None, :, None] * positions[:, None, :]).to(x.dtype).reshape(batch * self.heads, 1, keys)
        scores = bias.baddbmm(q.flatten(0, 1), k.flatten(0, 1).transpose(1, 2), alpha=self.head_dim**-0.5)
        scores = scores.reshape(batch, self.heads, length, keys)
        if mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            else:
                scores = scores + mask
        probs = scores.softmax(-1, dtype=torch.float32).to(v.dtype)
        return self.dense((probs @ v).transpose(1, 2).reshape(batch, length, width))


class _MLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width = config["hidden_size"]
        self.dense_h_to_4h = packed_linear(config, width, 4 * width, group, True)
        self.dense_4h_to_h = packed_linear(config, 4 * width, width, group, True)

    def forward(self, x):
        y = self.dense_h_to_4h(x)
        y = y * 0.5 * (1 + torch.tanh(0.79788456 * y * (1 + 0.044715 * y * y)))
        return self.dense_4h_to_h(y)


class _Layer(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.post_norm_residual = config.get("apply_residual_connection_post_layernorm", False)
        width = config["hidden_size"]
        eps = config.get("layer_norm_epsilon", 1e-5)
        self.input_layernorm = nn.LayerNorm(width, eps=eps)
        self.self_attention = _Attention(config, index, group)
        self.post_attention_layernorm = nn.LayerNorm(width, eps=eps)
        self.mlp = _MLP(config, group)

    def forward(self, x, slopes, mask, cache):
        norm = self.input_layernorm(x)
        x = (norm if self.post_norm_residual else x) + self.self_attention(norm, slopes, mask, cache)
        norm = self.post_attention_layernorm(x)
        return (norm if self.post_norm_residual else x) + self.mlp(norm)


class _Transformer(nn.Module):
    @property
    def embed_tokens(self):
        return self.word_embeddings

    @property
    def layers(self):
        return self.h

    @property
    def norm(self):
        return self.ln_f


class StandaloneBloom(_StandaloneDecoder):
    family = "bloom"
    tied_embedding_key = "transformer.word_embeddings.weight"
    tied_head_key = "lm_head.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != "bloom" or config.get("architectures") not in (None, [], ["BloomForCausalLM"]):
            raise ValueError("Expected a BloomForCausalLM checkpoint")
        if config.get("slow_but_exact") and config.get("pretraining_tp", 1) != 1:
            raise ValueError("Standalone BLOOM requires standard projection accumulation")
        if config.get("is_encoder_decoder") or config.get("add_cross_attention"):
            raise ValueError("Standalone BLOOM requires a decoder-only checkpoint")
        config = dict(config)
        config.setdefault("tie_word_embeddings", True)
        for name in ("hidden_size", "layers_hidden", "attention_heads", "vocab"):
            _positive_int(config.get(name), name)
        width = config["hidden_size"]
        if width % config["attention_heads"]:
            raise ValueError("hidden_size must be divisible by n_head")
        for name in ("tie_word_embeddings", "apply_residual_connection_post_layernorm"):
            if name in config and type(config[name]) is not bool:
                raise ValueError(f"{name} must be boolean")
        eps = _positive_float(config.get("layer_norm_epsilon", 1e-5), "layer_norm_epsilon")
        group = packed_group_size(config)
        self.config = config
        self.transformer = _Transformer()
        self.transformer.word_embeddings = nn.Embedding(config["vocab"], width)
        self.transformer.word_embeddings_layernorm = nn.LayerNorm(width, eps=eps)
        self.transformer.h = nn.ModuleList(_Layer(config, i, group) for i in range(config["layers_hidden"]))
        self.transformer.ln_f = nn.LayerNorm(width, eps=eps)
        self.lm_head = nn.Linear(width, config["vocab"], bias=False)
        self.layer_windows = (None,) * config["layers_hidden"]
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
        heads = self.config["attention_heads"]
        return alibi_slopes(heads, position_ids.device)
