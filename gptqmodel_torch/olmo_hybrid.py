# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OLMo Hybrid with released gated-delta and full-attention layers."""

import math
from types import SimpleNamespace

import torch
from torch import nn

from .checkpoint import CheckpointIndexView, JoinedCheckpointRows
from .hybrid_decoder import HybridDecoder
from .llama import _MLP, _positive_int, packed_linear
from .olmo2 import _Layer as _Olmo2Layer, _Olmo2Norm
from .qwen_delta import GatedDeltaNet


class OlmoGatedDeltaNet(GatedDeltaNet):
    def _init_layers(self, config, linear):
        self.allow_neg_eigval = config.linear_allow_neg_eigval
        spectrum = torch.empty(self.num_v_heads).uniform_(config.linear_a_log_min, config.linear_a_log_max)
        self.A_log = nn.Parameter(spectrum.log())
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        widths = (self.key_dim, self.key_dim, self.value_dim, self.num_v_heads, self.num_v_heads, self.value_dim)
        for name, width in zip(("q_proj", "k_proj", "v_proj", "a_proj", "b_proj", "g_proj"), widths, strict=True):
            self.add_module(name, linear(name, self.hidden_size, width))
        self.o_proj = linear("o_proj", self.value_dim, self.hidden_size)
        self.conv1d = self._new_convolution()
        self.o_norm = self.gated_norm_class(self.head_v_dim, 1e-5)

    @property
    def norm(self):
        return self.o_norm

    @property
    def out_proj(self):
        return self.o_proj

    def _project(self, x):
        qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
        gate = self.g_proj(x).unflatten(-1, (self.num_v_heads, self.head_v_dim))
        return qkv, gate, self.b_proj(x), self.a_proj(x)


class _LinearLayer(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        width, eps = config["hidden_size"], config["rms_norm_eps"]

        def projection(name, inputs, outputs):
            return packed_linear(config, inputs, outputs, None if name in ("a_proj", "b_proj") else group, False)

        self.linear_attn = OlmoGatedDeltaNet(SimpleNamespace(**config), index, projection_factory=projection)
        self.input_layernorm = _Olmo2Norm(width, eps)
        self.post_attention_layernorm = _Olmo2Norm(width, eps)
        self.mlp = _MLP(config, group)

    def forward(self, x, _rotations, padding, cache):
        update = self.linear_attn(self.input_layernorm(x), cache=cache, attention_mask=padding)
        x = x + update
        return x + self.mlp(self.post_attention_layernorm(x))


def _hybrid_layer(config, index, heads, kv_heads, head_dim, group):
    if config["layer_types"][index] == "linear_attention":
        return _LinearLayer(config, index, group)
    return _Olmo2Layer(config, index, heads, kv_heads, head_dim, group)


class StandaloneOlmoHybrid(HybridDecoder):
    family = "olmo_hybrid"
    layer_class = staticmethod(_hybrid_layer)
    final_norm_name = "norm"
    norm_class = _Olmo2Norm
    keep_in_fp32 = ("A_log", "dt_bias")

    def __init__(self, config):
        settings = {
            "rms_norm_eps": 1e-6, "linear_allow_neg_eigval": True, "linear_conv_kernel_dim": 4,
            "linear_a_log_min": 0.0, "linear_a_log_max": 16.0, **config,
        }
        width = _positive_int(settings.get("hidden_size"), "hidden_size")
        heads = _positive_int(settings.get("num_attention_heads"), "num_attention_heads")
        count = _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers")
        kinds = settings.get("layer_types")
        if kinds is None:
            kinds = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(count)]
            if "full_attention" not in kinds:
                kinds[-1] = "full_attention"
        if not isinstance(kinds, list) or len(kinds) != count or set(kinds) != {"full_attention", "linear_attention"}:
            raise ValueError("Olmo Hybrid requires full and linear attention in layer_types")
        settings["layer_types"] = kinds
        defaults = {"linear_num_key_heads": heads, "linear_num_value_heads": heads}
        for name, value in defaults.items():
            if settings.get(name) is None:
                settings[name] = value
            _positive_int(settings[name], name)
        key_heads, value_heads = settings["linear_num_key_heads"], settings["linear_num_value_heads"]
        if settings.get("linear_key_head_dim") is None:
            settings["linear_key_head_dim"] = 3 * width // (4 * key_heads)
        if settings.get("linear_value_head_dim") is None:
            settings["linear_value_head_dim"] = 2 * settings["linear_key_head_dim"]
        for name in ("linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim"):
            _positive_int(settings[name], name)
        low, high = settings["linear_a_log_min"], settings["linear_a_log_max"]
        if (value_heads % key_heads or type(settings["linear_allow_neg_eigval"]) is not bool
                or any(type(bound) not in (int, float) or not math.isfinite(bound) for bound in (low, high))
                or not 0 <= low < high or config.get("sliding_window") is not None or config.get("mlp_bias")):
            raise ValueError("Unsupported Olmo Hybrid recurrent or attention settings")
        super().__init__(settings)

    def rotary_embeddings(self, position_ids, dtype):
        return None if self.rope is None else super().rotary_embeddings(position_ids, dtype)

    def run_layer(self, layer, x, context, mask, recurrent_mask, cache):
        if isinstance(layer, _LinearLayer):
            mask = None if recurrent_mask is None else recurrent_mask.squeeze(-1)
        return layer(x, context, mask, cache)

    def normalize_checkpoint_index(self, index):
        refs = dict(index.refs)
        for i, layer in enumerate(self.model.layers):
            if not isinstance(layer, _LinearLayer):
                continue
            prefix = f"model.layers.{i}.linear_attn."
            names = tuple(prefix + part + "_conv1d.weight" for part in ("q", "k", "v"))
            parts = tuple(refs.pop(name, None) for name in names)
            if all(part is None for part in parts):
                continue
            key = prefix + "conv1d.weight"
            mixer = layer.linear_attn
            widths = (mixer.key_dim, mixer.key_dim, mixer.value_dim)
            if key in refs or any(part is None or part.shape != (width, 1, mixer.conv_kernel_size)
                                  for part, width in zip(parts, widths, strict=True)):
                raise ValueError(f"Invalid Olmo Hybrid convolution layout for {key}")
            dtype = parts[0].dtype
            if dtype not in (torch.float32, torch.float16, torch.bfloat16) or any(part.dtype != dtype for part in parts):
                raise ValueError(f"Invalid Olmo Hybrid convolution dtype for {key}")
            refs[key] = JoinedCheckpointRows(key, parts, tuple(mixer.conv1d.weight.shape), dtype)
        return index if refs.keys() == index.refs.keys() else CheckpointIndexView(refs)
