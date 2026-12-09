# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""EXAONE 3 and EXAONE 4 text decoders for native and released checkpoint keys."""

import math
import re

import torch
from torch import nn

from .checkpoint import rename_checkpoint_keys
from .deepseek import _RoutedMLP, _validate_groups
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
    _validate,
    packed_linear,
)
from .llama_layers import clamped_glu
from .ministral3 import StandaloneMinistral
from .mixtral import normalize_expert_index
from .nn import rotary_cos_sin
from .olmo2 import _Layer as _PostNormLayer


class _ReleasedAttention(_Attention):
    def __init__(self, *args):
        super().__init__(*args)
        self.out_proj = self._modules.pop("o_proj")

    @property
    def o_proj(self):
        return self.out_proj


class _ReleasedMLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner, bias = config["hidden_size"], config["intermediate_size"], config.get("mlp_bias", False)
        self.c_fc_0 = packed_linear(config, width, inner, group, bias)
        self.c_fc_1 = packed_linear(config, width, inner, group, bias)
        self.c_proj = packed_linear(config, inner, width, group, bias)

    def forward(self, x):
        return self.c_proj(_MLP.activation(self.c_fc_0(x)) * self.c_fc_1(x))


class _ReleasedBlock(nn.Module):
    def __init__(self, config, index, heads, kv, dim, group):
        super().__init__()
        self.ln_1 = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.attn = nn.Module()
        self.attn.attention = _ReleasedAttention(config, index, heads, kv, dim, group)
        self.ln_2 = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.mlp = _ReleasedMLP(config, group)

    def forward(self, x, rotations, mask, cache):
        x = x + self.attn.attention(self.ln_1(x), rotations, mask, cache)
        return x + self.mlp(self.ln_2(x))


class StandaloneExaone(_StandaloneDecoder):
    family = "exaone"
    tied_embedding_key = "transformer.wte.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        width = config.get("hidden_size", 2048)
        settings = {
            "vocab_size": 102400,
            "hidden_size": width,
            "num_attention_heads": 32,
            "num_hidden_layers": config.get("num_hidden_layers", config.get("num_layers", 32)),
            "rms_norm_eps": config.get("rms_norm_eps", config.get("layer_norm_epsilon", 1e-5)),
            "hidden_act": config.get("hidden_act", config.get("activation_function", "silu")),
            "tie_word_embeddings": True,
            **config,
            "intermediate_size": config.get("intermediate_size") or 4 * width,
        }
        # The native Transformers checkpoint writer serializes its Llama-based head name.
        if settings.get("architectures") == ["LlamaForCausalLM"]:
            settings["architectures"] = ["ExaoneForCausalLM"]
        if settings.get("sliding_window") is not None:
            raise ValueError("EXAONE 3 requires full attention")
        rope = dict(settings.get("rope_parameters") or settings.get("rope_scaling") or {})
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
        heads, kv, self.head_dim, group, self.rope, self.layer_windows = _validate(settings, self.family)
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
        self.transformer.wte = nn.Embedding(settings["vocab_size"], width)
        self.transformer.h = nn.ModuleList(
            _ReleasedBlock(settings, i, heads, kv, self.head_dim, group) for i in range(settings["num_hidden_layers"])
        )
        self.transformer.ln_f = _RMSNorm(width, settings["rms_norm_eps"])
        self.lm_head = nn.Linear(width, settings["vocab_size"], bias=False)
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
        rules = [(re.compile(pattern), replacement) for pattern, replacement in checkpoint_key_mapping(True).items()]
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
    def __init__(self, config, index, heads, kv, dim, group):
        nn.Module.__init__(self)
        self.self_attn = _Exaone4Attention(config, index, heads, kv, dim, group)
        self.mlp = _MLP(config, group)
        self.post_attention_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.post_feedforward_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])


def _exaone_attention_types(settings, count):
    if settings["sliding_window"] is None:
        return ["full_attention"] * count
    pattern = settings.get("sliding_window_pattern", 4)
    if type(pattern) is int:
        period = _positive_int(pattern, "sliding_window_pattern")
        return ["sliding_attention" if (i + 1) % period else "full_attention" for i in range(count)]
    if not isinstance(pattern, str) or not pattern or set(pattern) - {"L", "G"}:
        raise ValueError("Invalid EXAONE sliding_window_pattern")
    return [
        "sliding_attention" if pattern[i % len(pattern)] == "L" else "full_attention"
        for i in range(count)
    ]


class StandaloneExaone4(StandaloneMinistral):
    family = "exaone4"
    layer_class = _Exaone4Layer

    def __init__(self, config):
        if config.get("model_type") not in ("exaone4", "exaone4_5_text"):
            raise ValueError("Expected an EXAONE 4 text checkpoint")
        if config.get("attention_bias") or config.get("mlp_bias"):
            raise ValueError("EXAONE 4 requires bias-free projections")
        settings = {
            "hidden_size": 4096,
            "vocab_size": 102400,
            "num_hidden_layers": 32,
            "intermediate_size": 16384,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "rms_norm_eps": 1e-5,
            "sliding_window": 4096,
            **config,
            "model_type": "exaone4",
        }
        if settings.get("layer_types") is None:
            count = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
            settings["layer_types"] = _exaone_attention_types(settings, count)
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
        return self.down_proj(clamped_glu(self.gate_proj(x), self.up_proj(x), activate, self.limit))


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
        settings = {
            "rms_norm_eps": 1e-5,
            "sliding_window": 4096,
            "moe_intermediate_size": 1024,
            "num_experts_per_tok": 8,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "routed_scaling_factor": 2.5,
            **config,
            "n_routed_experts": config.get("n_routed_experts", config.get("num_experts", 64)),
            "n_shared_experts": config.get("n_shared_experts", config.get("num_shared_experts", 1)),
        }
        if any(settings.get(key) for key in ("attention_bias", "mlp_bias")):
            raise ValueError("K-EXAONE requires bias-free projections")
        if settings.get("scoring_func", "sigmoid") != "sigmoid" or settings.get("topk_method", "noaux_tc") != "noaux_tc":
            raise ValueError("K-EXAONE requires sigmoid routing with expert score correction")
        count = _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers")
        windows = settings.get("sliding_windows")
        if windows is not None:
            if not isinstance(windows, list) or len(windows) != count or any(
                type(window) is not int or window < 0 for window in windows
            ):
                raise ValueError("K-EXAONE requires one nonnegative sliding window per layer")
            kinds = ["sliding_attention" if window else "full_attention" for window in windows]
            if settings.get("layer_types") not in (None, kinds):
                raise ValueError("K-EXAONE layer_types must agree with sliding_windows")
            settings["layer_types"] = kinds
            settings["sliding_window"] = max(windows) or None
        if settings.get("layer_types") is None:
            settings["layer_types"] = _exaone_attention_types(settings, count)
        limits = settings.get("swiglu_limits")
        if limits is None:
            limits = [settings.get("swiglu_limit") or 0] * count
        if not isinstance(limits, list) or len(limits) != count or any(
            type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0 for limit in limits
        ):
            raise ValueError("K-EXAONE requires one nonnegative SwiGLU limit per layer")
        settings["swiglu_limits"] = limits
        if settings.get("mlp_layer_types") is None:
            prefix = settings.get("first_k_dense_replace", 1)
            if type(prefix) is not int or not 0 <= prefix <= count:
                raise ValueError("Invalid K-EXAONE first_k_dense_replace")
            settings["mlp_layer_types"] = ["dense"] * prefix + ["sparse"] * (count - prefix)
        mlp_types = settings["mlp_layer_types"]
        if not isinstance(mlp_types, list) or len(mlp_types) != count or any(
            kind not in ("dense", "sparse") for kind in mlp_types
        ):
            raise ValueError("K-EXAONE requires a dense or sparse MLP for each layer")
        _positive_int(settings["n_shared_experts"], "num_shared_experts")
        _positive_int(settings["moe_intermediate_size"], "moe_intermediate_size")
        _validate_groups(settings)
        super().__init__(settings)
        self.keep_in_fp32 = {
            f"model.layers.{index}.mlp.gate.{name}"
            for index, kind in enumerate(mlp_types)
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
