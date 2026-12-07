# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-J inference with parallel attention/MLP residuals and pairwise rotary embeddings."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear


def _rotate_prefix(value, cos, sin):
    width = cos.size(-1)
    even, odd = value[..., :width:2], value[..., 1:width:2]
    # Shared rotary tables store one copy of the frequencies in each half.
    cos, sin = cos[..., : width // 2], sin[..., : width // 2]
    rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)
    return torch.cat((rotated, value[..., width:]), dim=-1)


class _Attention(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.index = index
        width = config["n_embd"]
        self.head_dim = width // config["n_head"]
        self.q_proj = packed_linear(config, width, width, group, False)
        self.k_proj = packed_linear(config, width, width, group, False)
        self.v_proj = packed_linear(config, width, width, group, False)
        self.out_proj = packed_linear(config, width, width, group, False)

    def forward(self, x, rotations, mask, cache):
        shape = (*x.shape[:2], -1, self.head_dim)
        query = self.q_proj(x).reshape(shape).transpose(1, 2)
        key = self.k_proj(x).reshape(shape).transpose(1, 2)
        value = self.v_proj(x).reshape(shape).transpose(1, 2)
        query, key = _rotate_prefix(query, *rotations), _rotate_prefix(key, *rotations)
        if cache is not None:
            key, value = cache.update(key, value, self.index)
        mixed = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=mask is None and x.size(1) > 1
        )
        return self.out_proj(mixed.transpose(1, 2).reshape_as(x))


def _gelu_new(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))


class _MLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width = config["n_embd"]
        inner = config.get("n_inner")
        inner = 4 * width if inner is None else _positive_int(inner, "n_inner")
        self.fc_in = packed_linear(config, width, inner, group, True)
        self.fc_out = packed_linear(config, inner, width, group, True)
        activations = {"gelu_new": _gelu_new, "gelu": F.gelu, "relu": F.relu, "silu": F.silu}
        name = config.get("activation_function", "gelu_new")
        if name not in activations:
            raise ValueError(f"Unsupported GPT-J activation_function {name!r}")
        self.act = activations[name]

    def forward(self, x):
        return self.fc_out(self.act(self.fc_in(x)))


class _Block(nn.Module):
    def __init__(self, config, index, group, eps):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config["n_embd"], eps=eps)
        self.attn = _Attention(config, index, group)
        self.mlp = _MLP(config, group)

    def forward(self, hidden, rotations, mask, cache):
        x = self.ln_1(hidden)
        return self.attn(x, rotations, mask, cache) + self.mlp(x) + hidden


class _Backbone(nn.Module):
    @property
    def embed_tokens(self):
        return self.wte

    @property
    def layers(self):
        return self.h

    @property
    def norm(self):
        return self.ln_f


class StandaloneGPTJ(_StandaloneDecoder):
    family = "gptj"
    tied_embedding_key = "transformer.wte.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            ["GPTJForCausalLM"],
        ):
            raise ValueError("Expected a GPTJForCausalLM checkpoint")
        if config.get("add_cross_attention") or config.get("is_encoder_decoder"):
            raise ValueError("GPT-J requires a decoder-only checkpoint")
        if type(config.get("tie_word_embeddings", False)) is not bool:
            raise ValueError("tie_word_embeddings must be a boolean")
        width = _positive_int(config.get("n_embd", 4096), "n_embd")
        heads = _positive_int(config.get("n_head", 16), "n_head")
        count = _positive_int(config.get("n_layer", 28), "n_layer")
        vocab = _positive_int(config.get("vocab_size", 50400), "vocab_size")
        if width % heads:
            raise ValueError("n_embd must be divisible by n_head")
        self.head_dim = _positive_int(config.get("rotary_dim", 64), "rotary_dim")
        if self.head_dim % 2 or self.head_dim > width // heads:
            raise ValueError("rotary_dim must be even and fit inside each GPT-J head")
        eps = _positive_float(config.get("layer_norm_epsilon", 1e-5), "layer_norm_epsilon")
        group = packed_group_size(config)
        self.config = dict(config, n_embd=width, n_head=heads, hidden_size=width, vocab_size=vocab)
        self.rope = {"theta": 10000.0, "type": "default"}
        self.layer_windows = (None,) * count
        self.window = None
        self.mixed_windows = False
        self.transformer = _Backbone()
        self.transformer.wte = nn.Embedding(vocab, width)
        self.transformer.h = nn.ModuleList(_Block(self.config, i, group, eps) for i in range(count))
        self.transformer.ln_f = nn.LayerNorm(width, eps=eps)
        self.lm_head = nn.Linear(width, vocab, bias=True)
        self.tie_weights()
        self.eval()

    @property
    def model(self):
        return self.transformer

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
        token_type_ids=None,
    ):
        if token_type_ids is not None:
            if (input_ids is None) == (inputs_embeds is None):
                raise ValueError("Supply exactly one of input_ids or inputs_embeds")
            hidden = self.embed(input_ids) if inputs_embeds is None else inputs_embeds
            inputs_embeds = hidden + self.embed(token_type_ids)
            input_ids = None
        return super().forward(input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds)

    def project_logits(self, hidden):
        return self.lm_head(hidden).float()
