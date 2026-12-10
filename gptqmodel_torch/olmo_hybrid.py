# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OLMo Hybrid with released gated-delta and full-attention layers."""

from types import SimpleNamespace

import torch
from torch import nn

from .checkpoint import CheckpointIndexView, JoinedCheckpointRows
from .hybrid_config import olmo_hybrid_config
from .hybrid_decoder import HybridDecoder
from .llama import _MLP, packed_linear
from .olmo2 import _Layer as _Olmo2Layer
from .olmo2 import _Olmo2Norm
from .qwen_delta import GatedDeltaNet


class OlmoGatedDeltaNet(GatedDeltaNet):
    def _init_layers(self, config, linear):
        geometry = self.delta_net
        self.allow_neg_eigval = config.linear_allow_neg_eigval
        spectrum = torch.empty(geometry.value_heads).uniform_(config.linear_a_log_min, config.linear_a_log_max)
        self.A_log = nn.Parameter(spectrum.log())
        self.dt_bias = nn.Parameter(torch.ones(geometry.value_heads))
        widths = (*geometry.qkv_dims, geometry.value_heads, geometry.value_heads, geometry.value_dim)
        for name, width in zip(("q_proj", "k_proj", "v_proj", "a_proj", "b_proj", "g_proj"), widths, strict=True):
            self.add_module(name, linear(name, self.hidden_size, width))
        self.o_proj = linear("o_proj", geometry.value_dim, self.hidden_size)
        self.conv1d = self._new_convolution()
        self.o_norm = self.gated_norm_class(geometry.value_head_dim, 1e-5)

    @property
    def norm(self):
        return self.o_norm

    @property
    def out_proj(self):
        return self.o_proj

    def _project(self, x):
        geometry = self.delta_net
        qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
        gate = self.g_proj(x).unflatten(-1, (geometry.value_heads, geometry.value_head_dim))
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
        super().__init__(olmo_hybrid_config(config))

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
            widths = mixer.delta_net.qkv_dims
            if key in refs or any(part is None or part.shape != (width, 1, mixer.delta_net.conv_kernel_dim)
                                  for part, width in zip(parts, widths, strict=True)):
                raise ValueError(f"Invalid Olmo Hybrid convolution layout for {key}")
            dtype = parts[0].dtype
            if dtype not in (torch.float32, torch.float16, torch.bfloat16) or any(part.dtype != dtype for part in parts):
                raise ValueError(f"Invalid Olmo Hybrid convolution dtype for {key}")
            refs[key] = JoinedCheckpointRows(key, parts, tuple(mixer.conv1d.weight.shape), dtype)
        return index if refs.keys() == index.refs.keys() else CheckpointIndexView(refs)
