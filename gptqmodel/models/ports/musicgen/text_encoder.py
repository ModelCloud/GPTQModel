# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""T5 encoder for MusicGen text conditioning."""

import math

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import encoder_eager_attn
from gptqmodel_torch.encoder_traits import EncoderInputTraits

from ..runtime.attention import resolve_attn


class TextAttn(nn.Module):
    def __init__(self, config, attn_implementation="sdpa"):
        super().__init__()
        width = config["d_model"]
        self.attn_heads = config["num_heads"]
        self.head_dim = config["d_kv"]
        self.set_attn(attn_implementation)
        self.dropout = config.get("dropout_rate", 0.0)
        self.is_causal = False
        inner = self.attn_heads * self.head_dim
        self.q = nn.Linear(width, inner, bias=False)
        self.k = nn.Linear(width, inner, bias=False)
        self.v = nn.Linear(width, inner, bias=False)
        self.out = nn.Linear(inner, width, bias=False)

    def set_attn(self, name):
        self.attn_implementation = name
        self.attend = resolve_attn(name).kernel or encoder_eager_attn

    def forward(self, x, bias):
        views = [p(x).unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2) for p in (self.q, self.k, self.v)]
        attend = self.attend
        context, _ = attend(
            self, *views, None, scaling=1.0, dropout=self.dropout if self.training else 0.0,
            position_bias=bias,
        )
        return self.out(context.flatten(2))


class TextFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, inner = config["d_model"], config["d_ff"]
        activation = config["feed_forward_proj"]
        self.gated = activation.startswith("gated-")
        self.act = ACT2FN["gelu_new" if activation == "gated-gelu" else activation.removeprefix("gated-")]
        self.up = nn.Linear(width, inner, bias=False)
        self.gate = nn.Linear(width, inner, bias=False) if self.gated else None
        self.down = nn.Linear(inner, width, bias=False)
        self.dropout = nn.Dropout(config["dropout_rate"])

    def forward(self, x):
        if self.gated:
            y = self.act(self.gate(x)) * self.up(x)
        else:
            y = self.act(self.up(x))
        return self.down(self.dropout(y))


class TextLayer(nn.Module):
    def __init__(self, config, attn_implementation="sdpa"):
        super().__init__()
        self.self_attn = TextAttn(config, attn_implementation)
        self.mlp = TextFeedForward(config)
        self.input_layernorm = nn.RMSNorm(config["d_model"], eps=config["layer_norm_epsilon"])
        self.post_attn_layernorm = nn.RMSNorm(config["d_model"], eps=config["layer_norm_epsilon"])
        self.dropout = nn.Dropout(config["dropout_rate"])

    def forward(self, x, bias):
        x = x + self.dropout(self.self_attn(self.input_layernorm(x), bias))
        return x + self.dropout(self.mlp(self.post_attn_layernorm(x)))


class MusicgenTextEncoder(nn.Module):
    encoder_inputs = EncoderInputTraits("input_ids", ("attention_mask",))

    def __init__(self, config, attn_implementation="sdpa"):
        super().__init__()
        self.attn_implementation = attn_implementation
        self.token_embedding = nn.Embedding(config["vocab_size"], config["d_model"])
        self.relative_attn_bias = nn.Embedding(config["relative_attention_num_buckets"], config["num_heads"])
        self.layers = nn.ModuleList(
            TextLayer(config, attn_implementation) for _ in range(config["num_layers"])
        )
        self.final_layernorm = nn.RMSNorm(config["d_model"], eps=config["layer_norm_epsilon"])
        self.dropout = nn.Dropout(config["dropout_rate"])
        self.maximum_distance = config.get("relative_attention_max_distance", 128)

    def set_attn_implementation(self, attn_implementation):
        self.attn_implementation = attn_implementation
        for layer in self.layers:
            layer.self_attn.set_attn(attn_implementation)

    def position_bias(self, positions):
        relative = positions[None, :] - positions[:, None]
        buckets = self.relative_attn_bias.num_embeddings // 2
        exact = buckets // 2
        distance = relative.abs()
        log_bucket = exact + (
            torch.log(distance.clamp_min(exact).float() / exact)
            * ((buckets - exact) / math.log(self.maximum_distance / exact))
        ).long()
        bins = (relative > 0).long() * buckets + torch.where(distance < exact, distance, log_bucket.clamp_max(buckets - 1))
        return self.relative_attn_bias(bins).permute(2, 0, 1).unsqueeze(0)

    def forward(self, input_ids, attention_mask=None):
        x = self.dropout(self.token_embedding(input_ids))
        bias = self.position_bias(torch.arange(x.shape[1], device=x.device))
        if attention_mask is not None:
            bias = bias.masked_fill(~attention_mask[:, None, None, :].bool(), torch.finfo(bias.dtype).min)
        for layer in self.layers:
            x = layer(x, bias)
        return self.dropout(self.final_layernorm(x))


def text_checkpoint_key(key):
    name = key.removeprefix("text_encoder.")
    if name == "shared.weight" or name == "encoder.embed_tokens.weight":
        return "text_encoder.token_embedding.weight"
    if name == "encoder.final_layer_norm.weight":
        return "text_encoder.final_layernorm.weight"
    if name == "relative_attention_bias.weight":
        return "text_encoder.relative_attn_bias.weight"
    if not name.startswith("encoder.block."):
        return key
    index, tail = name.removeprefix("encoder.block.").split(".", 1)
    if tail == "layer.0.SelfAttention.relative_attention_bias.weight":
        return "text_encoder.relative_attn_bias.weight"
    names = {
        "layer.0.SelfAttention.q": "self_attn.q", "layer.0.SelfAttention.k": "self_attn.k",
        "layer.0.SelfAttention.v": "self_attn.v", "layer.0.SelfAttention.o": "self_attn.out",
        "layer.0.layer_norm": "input_layernorm", "layer.1.layer_norm": "post_attn_layernorm",
        "layer.1.DenseReluDense.wi": "mlp.up", "layer.1.DenseReluDense.wi_0": "mlp.gate",
        "layer.1.DenseReluDense.wi_1": "mlp.up", "layer.1.DenseReluDense.wo": "mlp.down",
    }
    module, param = tail.rsplit(".", 1)
    return f"text_encoder.layers.{index}.{names[module]}.{param}" if module in names else key
