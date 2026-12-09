# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ZAYA1 compressed convolutional attention and depth-local expert routing."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import bounded_math_attention
from .decoder_variants import LayerRotaryEmbedding, _PartialRotaryAttention
from .hybrid_decoder import HybridDecoder
from .llama import _MLP, _positive_int, _RMSNorm, packed_linear
from .mamba import causal_convolution
from .mixtral import apply_experts, normalize_expert_index
from .nn import CUDA_PROJECTION_TILE_ROWS, FixedRowLinear, fixed_row_projection
from .zaya_legacy import normalize_zaya_legacy_config, normalize_zaya_legacy_index


class _CCAProjection(nn.Module):
    def __init__(self, config, index, heads, kv_heads, dim, group):
        super().__init__()
        self.index, self.head_dim, self.repeats = index, dim, heads // kv_heads
        width, qsize, ksize = config["hidden_size"], heads * dim, kv_heads * dim
        bias = config.get("attention_bias", False)
        self.q_proj = packed_linear(config, width, qsize, group, bias)
        self.k_proj = packed_linear(config, width, ksize, group, bias)
        self.v_proj_current = packed_linear(config, width, ksize // 2, group, bias)
        self.v_proj_delayed = packed_linear(config, width, ksize // 2, group, bias)
        channels = qsize + ksize
        first, second = config["cca_time0"], config["cca_time1"]
        self.conv_qk_depthwise = nn.Conv1d(channels, channels, first, groups=channels)
        self.conv_qk_grouped = nn.Conv1d(channels, channels, second, groups=heads + kv_heads)
        self.history = first + second - 2

    def convolve(self, signal):
        # Both convolutions are valid kernels; together they need one shared causal prefix.
        padded = F.pad(signal, (self.history, 0))
        return self.conv_qk_grouped(self.conv_qk_depthwise(padded))

    def values(self, hidden, cache):
        delayed = self.v_proj_delayed(hidden)
        previous = cache.get_recurrent_state(self.index) if cache is not None else None
        if previous is None:
            bias = self.v_proj_delayed.bias
            previous = (
                delayed.new_zeros((hidden.size(0), delayed.size(-1)))
                if bias is None else bias.to(delayed).expand(hidden.size(0), -1)
            )
        if cache is not None:
            cache.update_recurrent_state(delayed[:, -1].clone(), self.index)
        return torch.cat((self.v_proj_current(hidden), torch.cat((previous[:, None], delayed[:, :-1]), dim=1)), dim=-1)

    def forward(self, hidden, padding, cache):
        if padding is not None:
            hidden = hidden * padding
        query, key = self.q_proj(hidden), self.k_proj(hidden)
        signal = torch.cat((query, key), dim=-1).transpose(1, 2)
        mixed = causal_convolution(self.convolve, self.history, signal, cache, self.index) if self.history else self.convolve(signal)
        delta_q, delta_k = mixed.transpose(1, 2).split((query.size(-1), key.size(-1)), dim=-1)
        key = key.unflatten(-1, (-1, self.head_dim))
        query = query.reshape(*key.shape[:-1], self.repeats, self.head_dim)
        blended = (query + key.unsqueeze(-2)) * 0.5
        q = blended.flatten(-3, -2) + delta_q.unflatten(-1, (-1, self.head_dim))
        k = blended.mean(dim=-2) + delta_k.reshape_as(key)
        return q, k, self.values(hidden, cache).reshape_as(key)


class _QKTemperature(nn.Module):
    def __init__(self, dim, kv_heads):
        super().__init__()
        self.temp = nn.Parameter(torch.empty(kv_heads))
        self.scale = dim**0.5

    def forward(self, q, k):
        def normalize(x):
            length = torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(torch.finfo(x.dtype).eps)
            # Scalar and vector low-precision reciprocals can round differently
            # when the query chunk changes. Round the FP32 quotient once.
            inverse = (self.scale / length.float()).to(x.dtype)
            return x * inverse

        return normalize(q), normalize(k) * self.temp[:, None]


class _ZayaAttention(_PartialRotaryAttention):
    def __init__(self, config, index, heads, kv_heads, dim, group):
        nn.Module.__init__(self)
        self.index, self.head_dim, self.scale, self.repeats = index, dim, None, heads // kv_heads
        self.qkv_proj = _CCAProjection(config, index, heads, kv_heads, dim, group)
        self.qk_norm = _QKTemperature(dim, kv_heads)
        self.o_proj = packed_linear(config, heads * dim, config["hidden_size"], group, config.get("attention_bias", False))

    def forward(self, hidden, rotations, mask, cache, *, padding=None):
        q, k, v = self.qkv_proj(hidden, padding, cache)
        q, k = self.qk_norm(q, k)
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        q, k, v = self.position_and_cache(q, k, v, rotations, cache)
        return self.o_proj(self.attend(q, k, v, mask).transpose(1, 2).flatten(2))

    def attend(self, q, k, v, mask):
        # A change in attention reduction can reach the top-1 router.
        if q.device.type == "cuda" and q.dtype in (torch.float16, torch.bfloat16):
            return bounded_math_attention(q, k, v, mask, self.scale)
        return super().attend(q, k, v, mask)


class _RouterMLP(nn.Module):
    def __init__(self, config, width, choices):
        super().__init__()
        self.norm = _RMSNorm(width, config["rms_norm_eps"])
        self.fc1 = FixedRowLinear(width, width)
        self.fc2 = FixedRowLinear(width, width)
        self.out_proj = FixedRowLinear(width, choices, bias=False)

    def forward(self, state):
        return self.out_proj(F.gelu(self.fc2(F.gelu(self.fc1(self.norm(state))))))


class _Router(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        width, choices = config["router_hidden_size"], config["num_experts"] + 1
        self.down_proj = FixedRowLinear(config["hidden_size"], width)
        self.router_mlp = _RouterMLP(config, width, choices)
        self.register_buffer("balancing_biases", torch.zeros(choices))
        if index:
            self.router_states_scale = nn.Parameter(torch.ones(width))

    def forward(self, hidden, previous):
        state = self.down_proj(hidden)
        if previous is not None:
            state = state + previous * self.router_states_scale
        probabilities = self.router_mlp(state).flatten(0, 1).softmax(-1)
        choice = (probabilities.float() + self.balancing_biases).argmax(dim=-1, keepdim=True)
        return probabilities.gather(-1, choice), choice, state


class _ZayaExperts(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.gate = _Router(config, index)
        self.experts = nn.ModuleList(_MLP(config, group) for _ in range(config["num_experts"]))

    def forward(self, hidden, previous):
        weights, choices, state = self.gate(hidden, previous)
        # The extra router choice skips the expert branch and has no expert module.
        routed = apply_experts(hidden.flatten(0, 1), self.experts, choices, weights.to(hidden.dtype))
        return routed.reshape_as(hidden), state


class _ResidualScale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.hidden_states_scale = nn.Parameter(torch.ones(width))
        self.hidden_states_bias = nn.Parameter(torch.zeros(width))
        self.residual_scale = nn.Parameter(torch.ones(width))
        self.residual_bias = nn.Parameter(torch.zeros(width))

    def forward(self, branch, residual):
        transformed = (branch + self.hidden_states_bias) * self.hidden_states_scale
        return transformed + (residual + self.residual_bias) * self.residual_scale


class _ZayaNorm(_RMSNorm):
    def forward(self, hidden):
        return super().forward(hidden.to(self.weight.dtype))


class _ZayaLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, dim, group):
        super().__init__()
        self.kind = config["layer_types"][index]
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.self_attn = _ZayaAttention(config, index, heads, kv_heads, dim, group)
        self.input_layernorm = _ZayaNorm(width, eps)
        self.post_attention_layernorm = _ZayaNorm(width, eps)
        self.post_attention_residual_scale = _ResidualScale(width)
        self.post_mlp_residual_scale = _ResidualScale(width)
        self.mlp = _ZayaExperts(config, index, group)

    def forward(self, hidden, rotations, mask, padding, cache, router):
        attention = self.self_attn(self.input_layernorm(hidden), rotations, mask, cache, padding=padding)
        hidden = self.post_attention_residual_scale(attention, hidden)
        branch, router = self.mlp(self.post_attention_layernorm(hidden), router)
        return self.post_mlp_residual_scale(branch, hidden), router


class StandaloneZaya(HybridDecoder):
    family = "zaya"
    layer_class = _ZayaLayer
    final_norm_name = "norm"
    norm_class = _ZayaNorm
    keep_in_fp32 = ("balancing_biases",)

    def __init__(self, config):
        legacy = config.get("zaya_use_eda") is True and config.get("layer_types") is None
        if legacy:
            config = normalize_zaya_legacy_config(config)
        settings = {
            "vocab_size": 262272, "hidden_size": 2048, "num_hidden_layers": 40,
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128,
            "rms_norm_eps": 1e-5, "tie_word_embeddings": True, "router_hidden_size": 256,
            "cca_time0": 2, "cca_time1": 2, "moe_intermediate_size": 2048, "num_experts": 16,
            "num_experts_per_tok": 1, "partial_rotary_factor": 0.5, "residual_in_fp32": True, **config,
        }
        depth = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
        kinds = settings.get("layer_types")
        if kinds is None:
            kinds = ["hybrid"] * depth
        if not isinstance(kinds, list) or len(kinds) != depth or set(kinds) - {"hybrid", "hybrid_sliding"}:
            raise ValueError("ZAYA1 layer_types must declare hybrid or hybrid_sliding for every layer")
        if "hybrid_sliding" in kinds:
            _positive_int(settings.get("sliding_window"), "sliding_window")
        for name in ("cca_time0", "cca_time1", "num_experts", "router_hidden_size", "moe_intermediate_size"):
            _positive_int(settings[name], name)
        if type(settings["num_experts_per_tok"]) is not int or settings["num_experts_per_tok"] != 1 or settings.get("mlp_bias"):
            raise ValueError("ZAYA1 uses a single expert decision and bias-free expert projections")
        for name in ("residual_in_fp32", "lm_head_bias"):
            if type(settings.get(name, False)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        params = settings.get("rope_parameters")
        if params is None:
            params = {"hybrid": {"rope_theta": 5000000}, "hybrid_sliding": {"rope_theta": 10000}}
        settings.update(layer_types=kinds, intermediate_size=settings["moe_intermediate_size"], rope_parameters=params)
        super().__init__(dict(settings, rope_parameters=None, rope_scaling=None))
        self.config["rope_parameters"] = params
        self.residual_in_fp32 = settings["residual_in_fp32"]
        self.rotary = LayerRotaryEmbedding(
            settings, dict.fromkeys(kinds, self.head_dim), params, default_factor=0.5,
        )
        self.legacy_layout = legacy
        if legacy:
            self.packed_config = {key: value for key, value in settings.items() if key != "rope_scaling"}
        width = settings["hidden_size"]
        self.model.input_hidden_states_scale = nn.Parameter(torch.ones(width))
        self.model.input_hidden_states_bias = nn.Parameter(torch.zeros(width))
        if settings.get("lm_head_bias", False):
            self.lm_head.bias = nn.Parameter(torch.zeros(settings["vocab_size"]))

    def prepare_embeddings(self, hidden):
        return (hidden + self.model.input_hidden_states_bias) * self.model.input_hidden_states_scale

    def project_logits(self, hidden):
        return fixed_row_projection(hidden, self.lm_head, CUDA_PROJECTION_TILE_ROWS)

    def initialize_runtime_buffers(self, device):
        self.rotary.initialize_runtime_buffers(device)

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary(position_ids, dtype)

    def layer_context(self, x, rotations):
        return {"rotations": rotations, "router": None}

    def run_layer(self, layer, x, context, mask, recurrent_mask, cache):
        # Resolve the current tokens' router states through depth. Cache pages
        # only carry the temporal CCA history and the delayed value operand.
        hidden = x.float() if self.residual_in_fp32 else x
        result, context["router"] = layer(
            hidden, context["rotations"][layer.kind], mask, recurrent_mask, cache, context["router"],
        )
        return result

    def normalize_checkpoint_index(self, index):
        config = self.config
        if self.legacy_layout:
            return normalize_zaya_legacy_index(index, config)
        return normalize_expert_index(
            index, config["num_experts"], config["hidden_size"], config["moe_intermediate_size"], "ZAYA1",
        )
