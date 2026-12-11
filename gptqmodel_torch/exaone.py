# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""EXAONE 3 and EXAONE 4 text decoders for native and released checkpoint keys."""

import math

import pcre
import torch
from torch import nn

from .checkpoint import rename_checkpoint_keys
from .deepseek import _RoutedMLP
from .exaone_config import exaone4_config, exaone_config, exaone_moe_config
from .exaone_keys import checkpoint_key_mapping
from .gpt2 import _Transformer
from .llama import (
    _MLP,
    _Attention,
    _Layer,
    _positive_float,
    _positive_int,
    _RMSNorm,
    _StandaloneDecoder,
)
from .llama_layers import clamped_glu
from .ministral3 import StandaloneMinistral
from .mixtral import normalize_expert_index
from .model_config import normalize_decoder_config, rotary_parameters
from .nn import rotary_cos_sin
from .olmo2 import _Layer as _PostNormLayer


class _ReleasedAttention(_Attention):
    output_projection_name = "out"



class _ReleasedMLP(_MLP):
    gate_name = "c_fc_0"
    up_name = "c_fc_1"
    down_name = "c_proj"


class _ReleasedBlock(nn.Module):
    def __init__(self, config, index, heads, kv, dim, group):
        super().__init__()
        self.input_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.self_attn = nn.Module()
        self.self_attn.attention = _ReleasedAttention(config, index, heads, kv, dim, group)
        self.post_attention_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.mlp = _ReleasedMLP(config, group)

    def forward(self, x, rotations, mask, cache):
        x = x + self.self_attn.attention(self.input_layernorm(x), rotations, mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class StandaloneExaone(_StandaloneDecoder):
    family = "exaone"
    tied_embedding_key = "transformer.token_embedding.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        settings = exaone_config(config)
        width = settings["hidden_size"]
        rope = dict(rotary_parameters(settings))
        kind = rope.get("rope_type", rope.get("type", "default"))
        self.rotary_kind = kind
        self.max_context = _positive_int(settings.get("max_position_embeddings", 2048), "max_position_embeddings")
        self.position_factor = 1.0
        self.attention_factor = 1.0
        if kind in ("linear", "dynamic", "longrope"):
            fixed = dict(rope)
            fixed.pop("type", None)
            fixed["rope_type"] = "default"
            factor = fixed.pop("factor", None)
            if kind == "longrope":
                self.original_context = _positive_int(
                    fixed.pop("original_max_position_embeddings", self.max_context), "original_max_position_embeddings"
                )
                if factor is None:
                    factor = self.max_context / self.original_context
                self.short_factor = fixed.pop("short_factor", None)
                self.long_factor = fixed.pop("long_factor", None)
                attention = fixed.pop("attention_factor", None)
                if attention is None and factor > 1:
                    if self.original_context <= 1:
                        raise ValueError("LongRoPE requires an original context greater than one")
                    attention = math.sqrt(1 + math.log(factor) / math.log(self.original_context))
                self.attention_factor = _positive_float(1.0 if attention is None else attention, "attention_factor")
            self.position_factor = _positive_float(factor, "factor")
            settings["rope_parameters"] = fixed
        else:
            if kind == "yarn":
                rope["original_max_position_embeddings"] = self.max_context
            settings["rope_parameters"] = rope
        heads, kv, self.head_dim, group, self.rope, self.layer_windows = normalize_decoder_config(settings, self.family)
        if kind == "dynamic" and self.head_dim <= 2:
            raise ValueError("Dynamic EXAONE rotary embeddings require head_dim > 2")
        if kind == "longrope":
            for factors in (self.short_factor, self.long_factor):
                if not isinstance(factors, list) or len(factors) != self.head_dim // 2:
                    raise ValueError("LongRoPE requires one short and one long factor per frequency")
                for factor in factors:
                    _positive_float(factor, "LongRoPE frequency factor")
        self.config = settings | config
        self.window = None
        self.mixed_windows = False
        self.transformer = _Transformer()
        self.transformer.token_embedding = nn.Embedding(settings["vocab"], width)
        self.transformer.h = nn.ModuleList(
            _ReleasedBlock(settings, i, heads, kv, self.head_dim, group) for i in range(settings["layers_hidden"])
        )
        self.transformer.final_layernorm = _RMSNorm(width, settings["rms_norm_eps"])
        self.lm_head = nn.Linear(width, settings["vocab"], bias=False)
        self.tie_weights()
        self.eval()

    @property
    def model(self):
        return self.transformer

    def rotary_embeddings(self, position_ids, dtype):
        if self.rotary_kind == "linear":
            position_ids = position_ids.float() / self.position_factor
        if self.rotary_kind not in ("dynamic", "longrope"):
            return super().rotary_embeddings(position_ids, dtype)
        lengths = position_ids.amax(dim=1, keepdim=True) + 1
        powers = torch.arange(0, self.head_dim, 2, device=position_ids.device, dtype=torch.float32) / self.head_dim
        if self.rotary_kind == "dynamic":
            stretch = self.position_factor * (lengths.clamp_min(self.max_context).float() / self.max_context - 1) + 1
            base = self.rope["theta"] * stretch.pow(self.head_dim / (self.head_dim - 2))
            inverse = 1.0 / base.pow(powers)
        else:
            short = torch.tensor(self.short_factor, device=position_ids.device, dtype=torch.float32)
            long = torch.tensor(self.long_factor, device=position_ids.device, dtype=torch.float32)
            factors = torch.where(lengths > self.original_context, long, short)
            inverse = 1.0 / (factors * self.rope["theta"] ** powers)
        cos, sin = rotary_cos_sin(position_ids, inverse[:, None, :], dtype, self.attention_factor)
        return cos.unsqueeze(1), sin.unsqueeze(1)

    def continuous_dispatch(self, **kwargs):
        dispatch = super().continuous_dispatch(**kwargs)
        # Match the native cache's initial full-prompt rotary basis separately for each request.
        dispatch.full_prefill = self.rotary_kind in ("dynamic", "longrope")
        return dispatch

    @staticmethod
    def normalize_checkpoint_index(index):
        rules = [(pcre.compile(pattern), replacement) for pattern, replacement in checkpoint_key_mapping(True).items()]
        def rename(name):
            for pattern, replacement in rules:
                key, count = pattern.subn(replacement, name)
                if count:
                    return key
            return name

        return rename_checkpoint_keys(index, rename, "EXAONE")


class _Exaone4Attention(_Attention):
    def __init__(self, config, index, heads, kv, dim, group):
        super().__init__(config, index, heads, kv, dim, group)
        self.per_head_qk_norm = True
        self.q_norm = _RMSNorm(dim, config["rms_norm_eps"])
        self.k_norm = _RMSNorm(dim, config["rms_norm_eps"])

    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k, rotations) if self.is_sliding else (q, k)


class _Exaone4Layer(_PostNormLayer):
    attention_class = _Exaone4Attention
    norm_class = _RMSNorm


class StandaloneExaone4(StandaloneMinistral):
    family = "exaone4"
    layer_class = _Exaone4Layer

    def __init__(self, config):
        settings = exaone4_config(config)
        super().__init__(settings)
        for layer, window in zip(self.model.layers, self.layer_windows):
            layer.self_attn.is_sliding = window is not None
        self.config["model_type"] = config["model_type"]


class _ExaoneClampedMLP(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.limit = config["layer_swiglu_limit"]

    def forward(self, x, activation=None):
        activate = self.activation if activation is None else activation
        return self.down(clamped_glu(self.gate(x), self.up(x), activate, self.limit))


class _ExaoneClampedExperts(_RoutedMLP):
    expert_class = _ExaoneClampedMLP


class _ExaoneMoeLayer(_Layer):
    attention_class = _Exaone4Attention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        limit = config["swiglu_limits"][index]
        sparse = config["mlp_layer_types"][index] == "sparse"
        if limit:
            self.mlp_class = _ExaoneClampedExperts if sparse else _ExaoneClampedMLP
            config = {**config, "layer_swiglu_limit": limit}
        elif sparse:
            self.mlp_class = _RoutedMLP
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.self_attn.is_sliding = config["layer_types"][index] == "sliding_attention"


class StandaloneExaoneMoe(_StandaloneDecoder):
    family = "exaone_moe"
    layer_class = _ExaoneMoeLayer
    auxiliary_tensor_prefixes = ("mtp.",)

    def __init__(self, config):
        settings = exaone_moe_config(config)
        super().__init__(settings)
        self.keep_in_fp32 = {
            f"model.layers.{index}.mlp.router.{name}"
            for index, kind in enumerate(settings["mlp_layer_types"])
            if kind == "sparse"
            for name in ("weight", "e_score_correction_bias")
        }

    def normalize_checkpoint_index(self, index):
        def rename(name):
            if name.endswith(".mlp.e_score_correction_bias"):
                return name.removesuffix("e_score_correction_bias") + "gate.e_score_correction_bias"
            return name

        index = rename_checkpoint_keys(index, rename, self.family)
        return normalize_expert_index(
            index, self.config["n_routed_experts"], self.config["hidden_size"],
            self.config["moe_intermediate_size"], self.family,
        )
