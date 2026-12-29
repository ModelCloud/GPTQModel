# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dory normalized decoder with loop-specific KV slots."""

import torch
from torch import nn

from .activations import ACT2FN
from .attention import bounded_math_attention, eager_gqa
from .checkpoint import rename_checkpoint_keys
from .llama import _Attention, _positive_float, _positive_int, _rotary, _StandaloneDecoder, packed_linear
from .nn import CUDA_PROJECTION_TILE_ROWS, fixed_row_projection


def dory_layout(layer_types, layers, leading, recurrent, trailing):
    counts = layers, leading, recurrent, trailing
    if any(type(count) is not int or count < 0 for count in counts) or layers != leading + recurrent + trailing:
        raise ValueError("Dory block counts must partition the decoder")
    if layer_types and "mlp" in layer_types:
        if any(count % 2 for count in counts) or layer_types[1::2] != ["mlp"] * (layers // 2):
            raise ValueError("Expected alternating Dory attention and MLP halves")
        layers, leading, recurrent, trailing = (count // 2 for count in counts)
        layer_types = layer_types[::2]
    return layer_types, layers, leading, recurrent, trailing


def dory_layer_visits(leading, recurrent, layers, loops, separate):
    stop = leading + recurrent
    for index in range(leading):
        yield index, index, True
    for turn in range(loops):
        offset = turn * recurrent if separate else 0
        for index in range(leading, stop):
            yield index, index + offset, separate or turn == loops - 1
    offset = recurrent * (loops - 1) if separate else 0
    for index in range(stop, layers):
        yield index, index + offset, True


def dory_release_names(layers):
    names = {"model.token_embedding.weight": "backbone.embeddings.weight"}
    released = {
        "self_attn.": {"q": "q_proj", "k": "k_proj", "v": "v_proj", "out": "o_proj", "gate": "g_proj"},
        "mlp.": {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"},
    }
    for index in range(layers):
        block = f"model.layers.{index}."
        attention, ffn = f"backbone.layers.{2 * index}.", f"backbone.layers.{2 * index + 1}."
        names[block + "lambda_1"], names[block + "lambda_2"] = attention + "attn_alpha", ffn + "mlp_alpha"
        for prefix, path, projections, scales in (
            ("self_attn.", attention, ("q", "k", "v", "out", "gate"), ("s_gate", "sqk")),
            ("mlp.", ffn, ("gate", "up", "down"), ("suv_gate", "suv_up")),
        ):
            for projection in projections:
                source = released[prefix][projection]
                for suffix in (".weight", ".bias"):
                    names[block + prefix + projection + suffix] = path + "mixer." + source + suffix
            for scale in scales:
                names[block + prefix + scale] = path + "mixer." + scale
    return names


class DoryL2Norm(nn.Module):
    def forward(self, x):
        value = x.float()
        return (value * torch.rsqrt(value.square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype)


class _FixedDoryL2Norm(DoryL2Norm):
    def forward(self, hidden):
        return fixed_row_projection(hidden, super().forward, CUDA_PROJECTION_TILE_ROWS)


def dory_interpolate(state, proposal, strength, scale):
    return state + strength.abs() * scale * (proposal - state)


def dory_gate(projected, scale, initial_scale, width):
    return torch.sigmoid(projected * (scale * (width**0.25 / initial_scale)).square())


def dory_ffn_input(gate, feature, gate_scale, feature_scale, activation, width_scale):
    return activation(gate * (gate_scale * width_scale)) * (feature * (feature_scale * width_scale))


class _DoryAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        width, query_width = config["hidden_size"], heads * head_dim
        self.gate = packed_linear(config, width, query_width, group, False)
        self.sqk = nn.Parameter(torch.empty(query_width))
        self.s_gate = nn.Parameter(torch.empty(query_width))
        self.initial = config["initializer_range"]
        self.sqk_scale = head_dim**0.5 / self.initial
        self.scale = head_dim ** -0.5
        self.norm = _FixedDoryL2Norm()

    def project_heads(self, x):
        q, k, v = super().project_heads(x)
        return self.norm(q), self.norm(k), v

    def position_qk(self, q, k, rotations):
        q, k = super().position_qk(q, k, rotations)
        scale = (self.sqk * self.sqk_scale).square().view(1, -1, 1, self.head_dim)
        return q * scale, k

    def forward(self, x, rotations, mask, cache, *, cache_slot=None, write=True):
        q, k, v = self.project_heads(x)
        q, k = self.position_qk(q, k, rotations)
        if cache is not None:
            update = cache.update if write else cache.preview
            k, v = update(k, v, self.index if cache_slot is None else cache_slot)
        if q.device.type == "cuda" and q.dtype in (torch.bfloat16, torch.float16):
            # Keep attention reductions stable across continuation batch and history shapes.
            context = bounded_math_attention(q, k, v, mask, self.scale).transpose(1, 2)
        else:
            context, _ = eager_gqa(q, k, v, mask, self.scale, self.repeats, 0.0, False, causal=True)
        gate = dory_gate(self.gate(x), self.s_gate, self.initial, x.size(-1))
        return self.out(self.norm(context.reshape_as(gate) * gate))


class _DoryMLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, expand = config["hidden_size"], config["intermediate_size"]
        bias = config["mlp_bias"]
        self.gate = packed_linear(config, width, expand, group, bias)
        self.up = packed_linear(config, width, expand, group, bias)
        self.down = packed_linear(config, expand, width, group, bias)
        self.suv_gate = nn.Parameter(torch.empty(expand))
        self.suv_up = nn.Parameter(torch.empty(expand))
        self.scale = width**0.5
        self.activation = ACT2FN[config["hidden_act"]]
        self.norm = _FixedDoryL2Norm()

    def forward(self, x):
        features = dory_ffn_input(self.gate(x), self.up(x), self.suv_gate, self.suv_up, self.activation, self.scale)
        return self.down(self.norm(features))


class _DoryLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.self_attn = _DoryAttention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _DoryMLP(config, group)
        self.norm = _FixedDoryL2Norm()
        self.lambda_1 = nn.Parameter(torch.empty(config["hidden_size"]))
        self.lambda_2 = nn.Parameter(torch.empty(config["hidden_size"]))
        self.scale = config["ngpt_alpha_init"] / config["initializer_range"]

    def forward(self, x, rotations, mask, cache, *, slot, write):
        state = self.norm(x)
        attended = self.self_attn(state, rotations, mask, cache, cache_slot=slot, write=write)
        state = self.norm(dory_interpolate(state, self.norm(attended), self.lambda_1, self.scale))
        proposal = self.norm(self.mlp(state))
        return dory_interpolate(state, proposal, self.lambda_2, self.scale)


class StandaloneDory(_StandaloneDecoder):
    family = "dory"
    layer_class = _DoryLayer

    @staticmethod
    def norm_class(width, epsilon):
        return _FixedDoryL2Norm()

    def __init__(self, config):
        settings = {
            "vocab": 131072, "hidden_size": 2560, "intermediate_size": 7168,
            "layers_hidden": 36, "attention_heads": 16, "key_value_heads": 4,
            "head_dim": 256, "hidden_act": "silu", "sliding_window": 1024, "mlp_bias": False,
            "n_input_layers": 8, "n_output_layers": 8, "n_recurrent_loops": 2,
            "recurrent_kv_cache_mode": "per_loop", "ngpt_alpha_init": 0.05, "initializer_range": 0.0177,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "default", "rope_theta": 10000000.0},
            },
            **config,
        }
        layers = _positive_int(settings["layers_hidden"], "layers_hidden")
        leading, trailing = settings["n_input_layers"], settings["n_output_layers"]
        recurrent = settings.get("n_recurrent_layers")
        if recurrent is None:
            if type(leading) is not int or type(trailing) is not int:
                raise ValueError("Dory input and output block counts must be integers")
            recurrent = layers - leading - trailing
        types, layers, leading, recurrent, trailing = dory_layout(
            settings.get("layer_types"), layers, leading, recurrent, trailing,
        )
        if types is None:
            types = ["full_attention" if index % 4 == 3 else "sliding_attention" for index in range(layers)]
        mode = settings["recurrent_kv_cache_mode"]
        if mode not in ("per_loop", "last_loop"):
            raise ValueError("Dory requires per_loop or last_loop KV cache")
        loops = _positive_int(settings["n_recurrent_loops"], "n_recurrent_loops")
        _positive_float(settings["initializer_range"], "initializer_range")
        _positive_float(settings["ngpt_alpha_init"], "ngpt_alpha_init")
        settings.update(
            layer_types=types, layers_hidden=layers, n_input_layers=leading,
            n_recurrent_layers=recurrent, n_output_layers=trailing,
        )
        super().__init__(settings)
        self.lm_head.register_parameter("logit_scale", nn.Parameter(torch.empty(settings["vocab"])))
        self.layer_visits = tuple(dory_layer_visits(leading, recurrent, layers, loops, mode == "per_loop"))
        self.layer_windows = tuple(self.layer_windows[index] for index, _, write in self.layer_visits if write)

    def rotary_embeddings(self, position_ids, dtype):
        return {window: _rotary(position_ids, self.head_dim, rope, dtype) for window, rope in self.rope.items()}

    def run_layers(self, x, input_ids, rotations, masks, cache):
        anchor = None
        for index, slot, write in self.layer_visits:
            if index == self.config["n_input_layers"] and self.config["n_recurrent_layers"]:
                normalized = self.model.norm(x)
                if anchor is None:
                    anchor = normalized
                x = anchor + normalized
            window = self.layer_windows[slot]
            x = self.model.layers[index](x, rotations[window], masks[window], cache, slot=slot, write=write)
        return x

    def project_logits(self, hidden):
        # Use the same CUDA reduction shape for prefill and append.
        logits = fixed_row_projection(hidden, self.lm_head, CUDA_PROJECTION_TILE_ROWS)
        return logits.float() * (
            self.lm_head.logit_scale.float() * (1 / self.config["initializer_range"])
        )

    def normalize_checkpoint_index(self, index):
        aliases = {value: key for key, value in dory_release_names(self.config["layers_hidden"]).items()}

        def canonical(name):
            if name in aliases:
                return aliases[name]
            if name.startswith("backbone.layers."):
                return ("model.layers." + name.removeprefix("backbone.layers.")).replace(".self_attn.g_proj.", ".self_attn.gate.")
            return name

        return rename_checkpoint_keys(index, canonical, "Dory")
