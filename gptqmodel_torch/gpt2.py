# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone GPT-2 inference and Conv1D checkpoint orientation."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import _TILE_BYTES, CheckpointIndexView
from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear


@dataclass(frozen=True)
class _Conv1DWeight:
    """Read GPT-2's [input, output] safetensors as ordinary [output, input] tiles."""

    name: str
    source: object

    @property
    def shape(self):
        return self.source.shape[::-1]

    @property
    def dtype(self):
        return self.source.dtype

    @property
    def wire(self):
        return self.source.wire

    def load(self, *, rows=None):
        if rows is None:
            return self.source.load().T
        start, stop = rows
        inputs, outputs = self.source.shape
        result = torch.empty((stop - start, inputs), dtype=self.dtype)
        # datashoal verifies contiguous source rows. Only retain the requested
        # output tile when traversing columns of the on-disk matrix.
        stride = max(1, _TILE_BYTES // (outputs * result.element_size()))
        for lo in range(0, inputs, stride):
            hi = min(inputs, lo + stride)
            result[:, lo:hi].copy_(self.source.load(rows=(lo, hi))[:, start:stop].T)
        return result


class _Attention(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        width = config["hidden_size"]
        self.index = index
        self.head_dim = width // config["n_head"]
        self.scale = self.head_dim**-0.5 if config.get("scale_attn_weights", True) else 1.0
        if config.get("scale_attn_by_inverse_layer_idx", False):
            self.scale /= index + 1
        self.upcast = config.get("reorder_and_upcast_attn", False)
        self.c_attn = packed_linear(config, width, 3 * width, group, True)
        self.c_proj = packed_linear(config, width, width, group, True)

    def forward(self, x, mask, cache):
        shape = (*x.shape[:2], -1, self.head_dim)
        q, k, v = (part.reshape(shape).transpose(1, 2) for part in self.c_attn(x).chunk(3, -1))
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        if self.upcast:
            q, k, v = q.float(), k.float(), v.float()
            if mask is not None and mask.is_floating_point():
                mask = mask.float()
        attention = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None and x.shape[1] > 1, scale=self.scale
        )
        return self.c_proj(attention.transpose(1, 2).reshape_as(x).to(x.dtype))


class _MLP(nn.Module):
    def __init__(self, config, group, activation):
        super().__init__()
        width = config["hidden_size"]
        inner = config.get("n_inner") or 4 * width
        self.c_fc = packed_linear(config, width, inner, group, True)
        self.c_proj = packed_linear(config, inner, width, group, True)
        self.activation = activation

    def forward(self, x):
        return self.c_proj(self.activation(self.c_fc(x)))


class _Block(nn.Module):
    def __init__(self, config, index, group, activation):
        super().__init__()
        width = config["hidden_size"]
        eps = config.get("layer_norm_epsilon", 1e-5)
        self.ln_1 = nn.LayerNorm(width, eps=eps)
        self.attn = _Attention(config, index, group)
        self.ln_2 = nn.LayerNorm(width, eps=eps)
        self.mlp = _MLP(config, group, activation)

    def forward(self, x, rotations, mask, cache):
        x = x + self.attn(self.ln_1(x), mask, cache)
        return x + self.mlp(self.ln_2(x))


class _Transformer(nn.Module):
    @property
    def embed_tokens(self):
        return self.wte

    @property
    def layers(self):
        return self.h

    @property
    def norm(self):
        return self.ln_f


class StandaloneGPT2(_StandaloneDecoder):
    family = "gpt2"
    tied_embedding_key = "transformer.wte.weight"
    tied_head_key = "lm_head.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") not in ("gpt2", "gpt-sw3") or config.get("architectures") not in (
            None, [], ["GPT2LMHeadModel"],
        ):
            raise ValueError("Expected a GPT2LMHeadModel checkpoint")
        if config.get("add_cross_attention") or config.get("is_encoder_decoder"):
            raise ValueError("Standalone GPT-2 requires a decoder-only checkpoint without cross-attention")
        config = dict(config)
        for name in ("n_layer", "n_head", "n_embd", "n_positions", "vocab_size"):
            _positive_int(config.get(name), name)
        if config.get("n_inner") is not None:
            _positive_int(config["n_inner"], "n_inner")
        width = config["hidden_size"] = config["n_embd"]
        if width % config["n_head"]:
            raise ValueError("n_embd must be divisible by n_head")
        config.setdefault("tie_word_embeddings", True)
        for name in (
            "tie_word_embeddings",
            "scale_attn_weights",
            "scale_attn_by_inverse_layer_idx",
            "reorder_and_upcast_attn",
        ):
            if name in config and type(config[name]) is not bool:
                raise ValueError(f"{name} must be boolean")
        eps = _positive_float(config.get("layer_norm_epsilon", 1e-5), "layer_norm_epsilon")
        activations = {
            "gelu_new": lambda x: F.gelu(x, approximate="tanh"),
            "gelu": F.gelu,
            "relu": F.relu,
            "silu": F.silu,
        }
        kind = config.get("activation_function", "gelu_new")
        if kind not in activations:
            raise ValueError(f"Unsupported GPT-2 activation_function {kind!r}")
        self.config = config
        group = packed_group_size(config)
        self.transformer = _Transformer()
        self.transformer.wte = nn.Embedding(config["vocab_size"], width)
        self.transformer.wpe = nn.Embedding(config["n_positions"], width)
        self.transformer.h = nn.ModuleList(
            _Block(config, i, group, activations[kind]) for i in range(config["n_layer"])
        )
        self.transformer.ln_f = nn.LayerNorm(width, eps=eps)
        self.lm_head = nn.Linear(width, config["vocab_size"], bias=False)
        self.layer_windows = (None,) * config["n_layer"]
        self.window = None
        self.mixed_windows = False
        self.tie_weights()
        self.eval()

    @property
    def model(self):
        return self.transformer

    def rotary_embeddings(self, position_ids, dtype):
        return None

    def add_position_embeddings(self, hidden, position_ids):
        return hidden + self.transformer.wpe(position_ids)

    def normalize_checkpoint_index(self, index):
        refs = index.refs.copy()
        for layer in range(len(self.transformer.h)):
            for projection in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
                key = f"transformer.h.{layer}.{projection}.weight"
                if key in refs:
                    if len(refs[key].shape) != 2:
                        raise ValueError(f"Expected a Conv1D matrix at {key}")
                    refs[key] = _Conv1DWeight(key, refs[key])
        return CheckpointIndexView(refs)
