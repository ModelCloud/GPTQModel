# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone OPT with learned positions and checkpoint-native packed projections."""

import torch
from torch import nn
from torch.nn import functional as F

from .llama import _AppendCache, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear
from .outputs import DecoderOutput


class _OPTAttention(nn.Module):
    def __init__(self, config, index, group, *, key_bias=None, attention_bias=None, attention=F.scaled_dot_product_attention):
        super().__init__()
        width = config["hidden_size"]
        self.index = index
        self.heads = config["num_attention_heads"]
        self.head_dim = width // self.heads
        self.attention = attention
        if attention_bias is None:
            attention_bias = config.get("enable_bias", True)
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            bias = key_bias if name == "k_proj" and key_bias is not None else attention_bias
            setattr(self, name, packed_linear(config, width, width, group, bias))

    def forward(self, x, mask, cache):
        def heads(projection):
            return projection(x).reshape(*x.shape[:2], self.heads, self.head_dim).transpose(1, 2)

        query, key, value = heads(self.q_proj), heads(self.k_proj), heads(self.v_proj)
        if cache is not None:
            key, value = cache.update(key, value, self.index)
        output = self.attention(query, key, value, attn_mask=mask, is_causal=mask is None and x.size(1) > 1)
        return self.out_proj(output.transpose(1, 2).reshape_as(x))


class _OPTLayer(nn.Module):
    def __init__(
        self, config, index, group, activation, *, key_bias=None, attention_bias=None,
        attention=F.scaled_dot_product_attention,
    ):
        super().__init__()
        width, inner = config["hidden_size"], config["ffn_dim"]
        self.before = config.get("do_layer_norm_before", True)
        self.activation = activation
        self.self_attn = _OPTAttention(
            config, index, group, key_bias=key_bias, attention_bias=attention_bias, attention=attention,
        )
        self.fc1 = packed_linear(config, width, inner, group, config.get("enable_bias", True))
        self.fc2 = packed_linear(config, inner, width, group, config.get("enable_bias", True))
        affine = config.get("layer_norm_elementwise_affine", True)
        self.self_attn_layer_norm = nn.LayerNorm(width, elementwise_affine=affine)
        self.final_layer_norm = nn.LayerNorm(width, elementwise_affine=affine)

    def forward(self, x, rotations, mask, cache):
        return self.feed_forward(self.attend(x, mask, cache))

    def attend(self, x, mask, cache):
        residual = x
        x = self.self_attn_layer_norm(x) if self.before else x
        x = residual + self.self_attn(x, mask, cache)
        return x if self.before else self.self_attn_layer_norm(x)

    def feed_forward(self, x):
        residual = x
        x = self.final_layer_norm(x) if self.before else x
        x = residual + self.fc2(self.activation(self.fc1(x)))
        return x if self.before else self.final_layer_norm(x)


class StandaloneOPT(_StandaloneDecoder):
    family = "opt"
    tied_embedding_key = "model.decoder.embed_tokens.weight"
    tied_head_key = "lm_head.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != "opt" or config.get("architectures") not in (None, [], ["OPTForCausalLM"]):
            raise ValueError("StandaloneOPT requires an OPTForCausalLM checkpoint")
        for name in (
            "vocab_size",
            "hidden_size",
            "ffn_dim",
            "num_attention_heads",
            "num_hidden_layers",
            "max_position_embeddings",
        ):
            _positive_int(config.get(name), name)
        width = config["hidden_size"]
        embed = config.get("word_embed_proj_dim", width)
        _positive_int(embed, "word_embed_proj_dim")
        if width % config["num_attention_heads"]:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        activations = {
            "relu": F.relu,
            "gelu": F.gelu,
            "silu": F.silu,
            "gelu_new": lambda x: F.gelu(x, approximate="tanh"),
        }
        activation = config.get("activation_function", "relu")
        if activation not in activations:
            raise ValueError(f"Unsupported OPT activation_function {activation!r}")
        group = packed_group_size(config)
        self.config = config.copy()
        self.tied_weights = config.get("tie_word_embeddings", True)
        self.model = nn.Module()
        decoder = self.model.decoder = nn.Module()
        decoder.embed_tokens = nn.Embedding(config["vocab_size"], embed)
        decoder.embed_positions = nn.Embedding(config["max_position_embeddings"] + 2, width)
        decoder.project_in = nn.Linear(embed, width, bias=False) if embed != width else nn.Identity()
        decoder.project_out = nn.Linear(width, embed, bias=False) if embed != width else nn.Identity()
        decoder.layers = nn.ModuleList(
            _OPTLayer(config, i, group, activations[activation]) for i in range(config["num_hidden_layers"])
        )
        decoder.final_layer_norm = nn.Identity()
        if config.get("do_layer_norm_before", True) and not config.get("_remove_final_layer_norm", False):
            decoder.final_layer_norm = nn.LayerNorm(
                width, elementwise_affine=config.get("layer_norm_elementwise_affine", True)
            )
        self.lm_head = nn.Linear(embed, config["vocab_size"], bias=False)
        self.layer_windows = (None,) * len(decoder.layers)
        self.window = None
        self.mixed_windows = False
        self.tie_weights()
        self.eval()

    def get_input_embeddings(self):
        return self.model.decoder.embed_tokens

    def tie_weights(self):
        if self.tied_weights:
            self.lm_head.weight = self.get_input_embeddings().weight

    @property
    def device(self):
        return self.get_input_embeddings().weight.device

    @property
    def dtype(self):
        return self.get_input_embeddings().weight.dtype

    def embed(self, input_ids):
        return self.get_input_embeddings()(input_ids)

    def prepare_embeddings(self, hidden):
        return self.model.decoder.project_in(hidden)

    def add_position_embeddings(self, hidden, position_ids):
        return hidden + self.model.decoder.embed_positions(position_ids + 2)

    def rotary_embeddings(self, position_ids, dtype):
        return None

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        if input_ids is not None:
            if input_ids.ndim != 2 or not input_ids.size(1):
                raise ValueError("input_ids must be a nonempty matrix of token IDs")
            inputs_embeds = self.embed(input_ids)
        elif (
            inputs_embeds.ndim != 3
            or not inputs_embeds.size(1)
            or inputs_embeds.size(2) != self.get_input_embeddings().embedding_dim
        ):
            raise ValueError("inputs_embeds must match the OPT token embedding width")
        if use_cache and cache is None:
            cache = _AppendCache(self.layer_windows)
        batch, length = inputs_embeds.shape[:2]
        offset = cache.get_seq_length() if cache is not None else 0
        timeline = torch.arange(length, device=inputs_embeds.device) + offset
        if attention_mask is None or attention_mask.ndim == 2:
            mask = torch.arange(offset + length, device=inputs_embeds.device) <= timeline[:, None]
            if attention_mask is not None:
                if attention_mask.shape != (batch, offset + length):
                    raise ValueError("attention_mask must cover all cached and current tokens")
                mask = mask & attention_mask[:, None, None, :].bool()
                if position_ids is None:
                    padding = attention_mask.long()
                    position_ids = (padding.cumsum(-1) * padding - 1)[:, offset:]
        elif attention_mask.ndim == 4:
            mask = attention_mask
        else:
            raise ValueError("attention_mask must be a 2-D padding mask or 4-D attention mask")
        if position_ids is None:
            position_ids = timeline[None, :]
        if position_ids.ndim != 2 or position_ids.size(1) != length or position_ids.size(0) not in (1, batch):
            raise ValueError("position_ids must match the input sequence and batch")
        decoder = self.model.decoder
        x = self.add_position_embeddings(self.prepare_embeddings(inputs_embeds), position_ids)
        for layer in decoder.layers:
            x = layer(x, None, mask, cache)
        return DecoderOutput(self.lm_head(decoder.project_out(decoder.final_layer_norm(x))), cache)
