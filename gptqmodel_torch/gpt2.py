# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone GPT-2 inference and Conv1D checkpoint orientation."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView, TransposedCheckpointWeight
from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear


def _backend_name(config):
    implementation = config.get("_attn_implementation") or config.get("attn_implementation")
    return "sdpa" if implementation is None else implementation


def _eager_attend(q, k, v, mask, scale, dropout, training, upcast, divide_scale=False, is_causal=False):
    if upcast:
        scores = q.float() @ k.float().transpose(-1, -2)
    else:
        scores = q @ k.transpose(-1, -2)
    if divide_scale:
        scores = scores / math.sqrt(q.size(-1))
    else:
        scores = scores * scale
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + mask
    elif is_causal:
        positions = torch.arange(k.size(-2), device=q.device)
        allowed = positions[None, :] <= positions[-q.size(-2):, None]
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1).to(v.dtype)
    weights = F.dropout(weights, p=dropout, training=training)
    return weights @ v


class _Attn(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        width = config["hidden_size"]
        self.index = index
        self.head_dim = width // config["attention_heads"]
        self.scale = self.head_dim**-0.5 if config.get("scale_attn_weights", True) else 1.0
        if config.get("scale_attn_by_inverse_layer_idx", False):
            self.scale /= index + 1
        self.upcast = config.get("reorder_and_upcast_attn", False)
        self.eager = _backend_name(config) == "eager"
        self.divide_scale = config.get("_divide_attention_scale", False)
        self.attn_dropout = config.get("attn_pdrop", 0.0)
        self.resid_dropout = nn.Dropout(config.get("resid_pdrop", 0.0))
        self.fused_qkv = packed_linear(config, width, 3 * width, group, True)
        self.out = packed_linear(config, width, width, group, True)

    def forward(self, x, mask, cache):
        shape = (*x.shape[:2], -1, self.head_dim)
        q, k, v = (part.reshape(shape).transpose(1, 2) for part in self.fused_qkv(x).chunk(3, -1))
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        if self.eager:
            attn = _eager_attend(
                q, k, v, mask, self.scale, self.attn_dropout, self.training, self.upcast, self.divide_scale,
                mask is None and x.shape[1] > 1,
            )
        else:
            attn = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                is_causal=mask is None and x.shape[1] > 1,
                scale=self.scale,
                dropout_p=self.attn_dropout if self.training else 0.0,
            )
        return self.resid_dropout(self.out(attn.transpose(1, 2).reshape_as(x).to(x.dtype)))


class _MLP(nn.Module):
    input_projection_name = "up"
    output_projection_name = "down"

    def __init__(self, config, group, activation):
        super().__init__()
        width = config["hidden_size"]
        inner = config.get("n_inner") or 4 * width
        self.add_module(self.input_projection_name, packed_linear(config, width, inner, group, True))
        self.add_module(self.output_projection_name, packed_linear(config, inner, width, group, True))
        self.activation = activation

    def forward(self, x):
        hidden = self.activation(getattr(self, self.input_projection_name)(x))
        return getattr(self, self.output_projection_name)(hidden)


class _Block(nn.Module):
    def __init__(self, config, index, group, activation):
        super().__init__()
        width = config["hidden_size"]
        eps = config.get("layer_norm_epsilon", 1e-5)
        self.input_layernorm = nn.LayerNorm(width, eps=eps)
        self.self_attn = _Attn(config, index, group)
        self.post_attn_layernorm = nn.LayerNorm(width, eps=eps)
        self.mlp = _MLP(config, group, activation)

    def forward(self, x, rotations, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return x + self.mlp(self.post_attn_layernorm(x))


class _Transformer(nn.Module):

    @property
    def layers(self):
        return self.h

    @property
    def norm(self):
        return self.final_layernorm


class StandaloneGPT2(_StandaloneDecoder):
    family = "gpt2"
    tied_embedding_key = "transformer.token_embedding.weight"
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
        for name in ("layers_hidden", "attention_heads", "n_embd", "n_positions", "vocab"):
            _positive_int(config.get(name), name)
        if config.get("n_inner") is not None:
            _positive_int(config["n_inner"], "n_inner")
        width = config["hidden_size"] = config["n_embd"]
        if width % config["attention_heads"]:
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
        self.transformer.token_embedding = nn.Embedding(config["vocab"], width)
        self.transformer.wpe = nn.Embedding(config["n_positions"], width)
        self.transformer.h = nn.ModuleList(
            _Block(config, i, group, activations[kind]) for i in range(config["layers_hidden"])
        )
        self.transformer.final_layernorm = nn.LayerNorm(width, eps=eps)
        if not self.backbone_only:
            self.lm_head = nn.Linear(width, config["vocab"], bias=False)
        self.layer_windows = (None,) * config["layers_hidden"]
        self.window = None
        self.mixed_windows = False
        self.tie_weights()
        self.eval()

    @property
    def model(self):
        return self.transformer

    @property
    def text_backbone(self):
        return self.transformer

    def rotary_embeddings(self, position_ids, dtype):
        return None

    def add_position_embeddings(self, hidden, position_ids):
        return hidden + self.transformer.wpe(position_ids)

    def normalize_checkpoint_index(self, index):
        return _normalize_conv1d_checkpoint(index, "transformer", len(self.transformer.h))


def _normalize_conv1d_checkpoint(index, prefix, layers):
    refs = index.refs.copy()
    for layer in range(layers):
        for projection in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
            key = f"{prefix}.h.{layer}.{projection}.weight"
            if key in refs:
                if len(refs[key].shape) != 2:
                    raise ValueError(f"Expected a Conv1D matrix at {key}")
                refs[key] = TransposedCheckpointWeight(key, refs[key])
    return CheckpointIndexView(refs)
