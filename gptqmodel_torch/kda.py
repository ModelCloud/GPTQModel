# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kimi Delta Attention with request-local convolution and key-channel memory."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .deepseek import _DeepseekLayer, _fp32_router_keys, _GroupedExpertDecoder, _validate_groups
from .deepseek_config import expert_layer_config
from .hybrid_decoder import HybridDecoder
from .llama import _positive_int, _RMSNorm, packed_linear
from .mamba import causal_convolution
from .qwen_delta import l2norm, recurrent_delta


class KimiDeltaAttention(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        linear = config["linear_attn_config"]
        self.index = index
        self.heads = linear["attention_heads"]
        self.kv_heads = linear["key_value_heads"]
        self.dim = linear["head_dim"]
        self.kernel = linear["short_conv_kernel_size"]
        kimi = config["model_type"] == "kimi_linear"
        ling = config["model_type"] == "bailing_hybrid"
        self.fp32_qk_norm = kimi or ling
        self.skip_padding = kimi and config.get("kimi_release_layout", False)
        self.fp32_beta = self.skip_padding or ling
        self.full_gate_projection = config.get("kda_use_full_proj", False)
        self.full_forget_projection = config.get("kda_use_full_forget_proj", self.full_gate_projection)
        self.lower_bound = config.get("kda_gate_lower_bound")
        self.safe_gate = config.get("kda_safe_gate", False)
        self.beta_scale = 2 if config.get("kda_allow_neg_eigval", False) else 1

        hidden = config["hidden_size"]
        width, kv_width = self.heads * self.dim, self.kv_heads * self.dim
        self.q_proj = packed_linear(config, hidden, width, group, False)
        self.k_proj = packed_linear(config, hidden, kv_width, group, False)
        self.v_proj = packed_linear(config, hidden, kv_width, group, False)
        self.o_proj = packed_linear(config, width, hidden, group, False)
        self.b_proj = packed_linear(config, hidden, self.heads, group if kimi else None, False)
        for name, channels in (("q_conv1d", width), ("k_conv1d", kv_width), ("v_conv1d", kv_width)):
            self.add_module(name, nn.Conv1d(channels, channels, self.kernel, groups=channels, bias=False))
        gate_group = group if kimi else None
        for gate, full, full_group in (("f", self.full_forget_projection, group if ling else None),
                                       ("g", self.full_gate_projection, group)):
            if full:
                self.add_module(f"{gate}_proj", packed_linear(config, hidden, width, full_group, False))
            else:
                self.add_module(f"{gate}_a_proj", packed_linear(config, hidden, self.dim, gate_group, False))
                self.add_module(f"{gate}_b_proj", packed_linear(config, self.dim, width, gate_group, False))
        decay_shape = (self.heads,) if ling else (1, 1, self.heads, 1)
        self.A_log = nn.Parameter(torch.zeros(decay_shape))
        self.dt_bias = nn.Parameter(torch.zeros(width))
        self.o_norm = _RMSNorm(self.dim, config["rms_norm_eps"])

    def convolve(self, signal):
        weights = torch.cat((self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight))
        return F.conv1d(signal, weights, padding=self.kernel - 1, groups=weights.size(0))

    def masked_convolution(self, signal, lengths, cache):
        history = cache.get_conv_state(self.index) if cache is not None else None
        if history is None:
            history = signal.new_zeros(*signal.shape[:2], self.kernel)
        joined = torch.cat((history, signal), dim=-1)
        if cache is not None:
            end = lengths[:, None] + torch.arange(self.kernel, device=signal.device)
            final = joined.gather(-1, end[:, None].expand(-1, signal.size(1), -1))
            cache.update_conv_state(final, self.index, conv_kernel_size=self.kernel)
        return self.convolve(joined)[..., self.kernel : self.kernel + signal.size(-1)]

    def forward(self, x, _rotations, padding, cache):
        # Released Kimi removes padding before its causal convolution and
        # recurrence. Solar and the native Kimi port zero padded inputs.
        order = lengths = None
        if padding is not None:
            if self.skip_padding:
                active = padding.squeeze(-1).bool()
                order = active.to(torch.int32).argsort(dim=1, descending=True, stable=True)
                lengths = active.sum(1)
                x = x.gather(1, order[..., None].expand_as(x))
            elif x.size(0) > 1 and x.size(1) > 1:
                x = x * padding

        signal = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1).transpose(1, 2)
        if order is None:
            mixed = causal_convolution(self.convolve, self.kernel, signal, cache, self.index)
        else:
            mixed = self.masked_convolution(signal, lengths, cache)
        widths = (self.heads * self.dim, self.kv_heads * self.dim, self.kv_heads * self.dim)
        q, k, v = (t.unflatten(-1, (-1, self.dim)) for t in F.silu(mixed).transpose(1, 2).split(widths, dim=-1))
        if self.heads != self.kv_heads:
            repeat = self.heads // self.kv_heads
            k, v = (t.repeat_interleave(repeat, dim=2) for t in (k, v))

        decay = self.f_proj(x) if self.full_forget_projection else self.f_b_proj(self.f_a_proj(x))
        output_gate = self.g_proj(x) if self.full_gate_projection else self.g_b_proj(self.g_a_proj(x))
        rate = self.b_proj(x)
        if self.fp32_qk_norm:
            q, k = q.float(), k.float()
        if self.fp32_beta:
            rate = rate.float()
        rate = rate.sigmoid() * self.beta_scale
        decay = (decay.float() + self.dt_bias.float()).unflatten(-1, (self.heads, self.dim))
        scale = self.A_log.float().view(1, 1, self.heads, 1).exp()
        if self.safe_gate:
            log_decay = self.lower_bound * (scale * decay).sigmoid()
        else:
            log_decay = -scale * F.softplus(decay)
            if self.lower_bound is not None:
                log_decay = log_decay.clamp_min(self.lower_bound)
        if order is not None:
            valid = torch.arange(x.size(1), device=x.device) < lengths[:, None]
            rate = rate.masked_fill(~valid[..., None], 0)
            log_decay = log_decay.masked_fill(~valid[..., None, None], 0)

        q, k = l2norm(q).float() * self.dim**-0.5, l2norm(k).float()
        q, k, v, log_decay, rate = (t.transpose(1, 2).float() for t in (q, k, v, log_decay, rate))
        state = cache.get_recurrent_state(self.index) if cache is not None else None
        output, state = recurrent_delta(q, k, v, log_decay, rate, state)
        if cache is not None:
            cache.update_recurrent_state(state, self.index)

        # The recurrent kernel rounds its output before the FP32 gated norm.
        output = self.o_norm(output.to(x.dtype).float())
        output = (output * output_gate.view_as(output).float().sigmoid()).flatten(2)
        if order is not None:
            output = output.masked_fill(~valid[..., None], 0)
            output = torch.zeros_like(output).scatter_(1, order[..., None].expand_as(output), output)
        return self.o_proj(output.to(x.dtype))


class _KDALayer(_DeepseekLayer):
    delta_class = KimiDeltaAttention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        linear = config["layer_types"][index] == "linear_attention"
        attention = self.delta_class(config, index, group) if linear else None
        super().__init__(config, index, heads, kv_heads, head_dim, group, attention=attention)
        self.linear = linear


class _KDADecoder(HybridDecoder, _GroupedExpertDecoder):
    final_norm_name = "norm"
    mask_single_recurrent_token = True

    def __init__(self, config):
        count = _positive_int(config.get("layers_hidden"), "layers_hidden")
        if config.get("sliding_window") is not None:
            raise ValueError("KDA hybrids require full causal attention on non-recurrent layers")
        first_sparse = config["first_k_dense_replace"]
        if type(first_sparse) is not int or not 0 <= first_sparse <= count:
            raise ValueError("Invalid first_k_dense_replace")
        types = config["layer_types"]
        if not isinstance(types, (list, tuple)) or len(types) != count or any(
            kind not in ("full_attention", "linear_attention") for kind in types
        ):
            raise ValueError("layer_types must declare full or linear attention for each decoder layer")
        linear = config["linear_attn_config"]
        heads = _positive_int(linear["attention_heads"], "linear_attn_config.num_heads")
        kv_heads = _positive_int(linear["key_value_heads"], "linear_attn_config.num_kv_heads")
        if heads % kv_heads:
            raise ValueError("KDA query heads must be divisible by key/value heads")
        for field in ("head_dim", "short_conv_kernel_size"):
            _positive_int(linear[field], f"linear_attn_config.{field}")
        if (floor := config.get("kda_gate_lower_bound")) is not None and (
            type(floor) not in (int, float) or not math.isfinite(floor) or floor > 0
        ):
            raise ValueError("kda_gate_lower_bound must be a finite nonpositive number")
        for field in ("kda_use_full_proj", "kda_allow_neg_eigval"):
            if field in config and type(config[field]) is not bool:
                raise ValueError(f"{field} must be a boolean")
        _validate_groups(config)
        super().__init__(expert_layer_config(config))
        self.keep_in_fp32 = _fp32_router_keys(self) | {"A_log", "dt_bias"}

    def run_layer(self, layer, x, context, mask, recurrent_mask, cache):
        return layer(x, context, recurrent_mask if layer.linear else mask, cache)

    def run_layers(self, x, input_ids, rotations, masks, cache, *, padding=None):
        # Dispatch batches equal physical cache offsets and supplies an all-one mask.
        if getattr(cache, "is_paged_dispatch_cache", False):
            padding = None
        return super().run_layers(x, input_ids, rotations, masks, cache, padding=padding)

    def rotary_embeddings(self, position_ids, dtype):
        return None
