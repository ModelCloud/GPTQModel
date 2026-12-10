# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone MPT causal language model with fused QKV and ALiBi."""

import math
from functools import partial
from types import SimpleNamespace

import torch
from torch import nn

from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size, packed_linear
from .mpt_layers import MptBlock, build_mpt_alibi_tensor


class _Block(MptBlock):
    def forward(self, hidden, bias, mask, cache):
        length = hidden.size(1)
        if mask is None and length > 1:
            mask = torch.ones(length, length, dtype=torch.bool, device=hidden.device).triu(1)
        elif mask is not None:
            mask = ~mask if mask.dtype == torch.bool else mask.bool()
        return super().forward(hidden, bias, mask, layer_past=cache)


class _Transformer(nn.Module):
    @property
    def embed_tokens(self):
        return self.wte

    @property
    def layers(self):
        return self.blocks

    @property
    def norm(self):
        return self.norm_f


class StandaloneMpt(_StandaloneDecoder):
    family = "mpt"
    tied_embedding_key = "transformer.wte.weight"
    tied_head_key = "lm_head.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            ["MptForCausalLM"],
            ["MPTForCausalLM"],
        ):
            raise ValueError("Expected an MPT causal language model checkpoint")
        config = {
            "d_model": 2048,
            "attention_heads": 16,
            "layers_hidden": 24,
            "vocab": 50368,
            "max_seq_len": 2048,
            "layer_norm_epsilon": 1e-5,
            "tie_word_embeddings": True,
            **config,
        }
        attention = config.get("attn_config")
        if attention is not None and not isinstance(attention, dict):
            raise ValueError("Expected an MPT attention configuration")
        attention = {
            "softmax_scale": None,
            "clip_qkv": None,
            "alibi_bias_max": 8,
            "attn_pdrop": 0.0,
            **(attention or {}),
        }
        if (
            attention.get("attn_type", "multihead_attention") != "multihead_attention"
            or attention.get("kv_n_heads", config["attention_heads"]) != config["attention_heads"]
            or attention.get("rope")
            or attention.get("qk_gn")
            or attention.get("sliding_window_size", -1) not in (None, -1)
            or attention.get("alibi", True) is not True
            or any(attention.get(key) for key in ("prefix_lm", "qk_ln", "attn_uses_sequence_id"))
            or config.get("expansion_ratio", 4) != 4
            or config.get("no_bias", True) is not True
            or config.get("norm_type", "low_precision_layernorm") not in ("layernorm", "low_precision_layernorm")
            or config.get("is_encoder_decoder")
            or config.get("add_cross_attention")
            or config.get("logit_scale") not in (None, 1)
        ):
            raise ValueError("Standalone MPT requires a bias-free causal multihead ALiBi decoder with a 4x FFN")
        for name in ("d_model", "attention_heads", "layers_hidden", "max_seq_len", "vocab"):
            _positive_int(config[name], name)
        width = config["d_model"]
        if width % config["attention_heads"]:
            raise ValueError("MPT d_model must be divisible by n_heads")
        if type(config["tie_word_embeddings"]) is not bool:
            raise ValueError("tie_word_embeddings must be boolean")
        eps = _positive_float(config["layer_norm_epsilon"], "layer_norm_epsilon")
        for name in ("softmax_scale", "clip_qkv", "alibi_bias_max"):
            value = attention[name]
            if (value is not None or name == "alibi_bias_max") and (
                type(value) not in (int, float) or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be finite")
        if attention["clip_qkv"] is not None and attention["clip_qkv"] < 0:
            raise ValueError("clip_qkv must be nonnegative")
        self.bias_max = attention["alibi_bias_max"]
        self.config = config
        settings = SimpleNamespace(
            d_model=width, attention_heads=config["attention_heads"], layer_norm_epsilon=eps, attn_config=SimpleNamespace(**attention)
        )
        linear = partial(packed_linear, config, group_size=packed_group_size(config))
        self.transformer = _Transformer()
        self.transformer.wte = nn.Embedding(config["vocab"], width)
        self.transformer.blocks = nn.ModuleList(_Block(settings, i, linear=linear) for i in range(config["layers_hidden"]))
        self.transformer.norm_f = nn.LayerNorm(width, eps=eps, bias=False)
        self.lm_head = nn.Linear(width, config["vocab"], bias=False)
        self.layer_windows = (None,) * config["layers_hidden"]
        self.window = None
        self.mixed_windows = False
        self.tie_weights()
        self.eval()

    @property
    def model(self):
        return self.transformer

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary_embeddings_for_step(position_ids, dtype, None)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        length = position_ids.size(-1)
        row_lengths = None
        if getattr(cache, "is_paged_dispatch_cache", False):
            row_lengths = [request.position + length for request in cache.requests]
            length = max(row_lengths)
            if min(row_lengths) == length:
                row_lengths = None
        elif cache is not None:
            length += cache.get_seq_length()
        if length > self.config["max_seq_len"]:
            raise ValueError("MPT sequence exceeds max_seq_len")
        # ALiBi depends on physical keys, including padding, independently of rotary-style position IDs.
        return build_mpt_alibi_tensor(
            self.config["attention_heads"], length, self.bias_max, position_ids.device, row_lengths=row_lengths
        )
