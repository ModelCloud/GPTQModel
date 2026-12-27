# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Griffin blocks with request-local RG-LRU state and sliding attention."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .gemma import _GemmaNorm
from .hybrid_decoder import HybridDecoder, _HybridCache
from .llama import _positive_float, _positive_int, _rotary, packed_linear
from .llama_layers import GatedMLP
from .mamba import causal_depthwise
from .nn import softcap_logits


class _GriffinCache(_HybridCache):
    def __init__(self, windows):
        super().__init__(windows)
        self.segment_start = None
        self.next_position = None
        self.valid_keys = None


class _RealGatedLRU(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        block = width // heads
        self.recurrent_param = nn.Parameter(torch.empty(width))
        for name in ("input", "recurrent"):
            self.register_parameter(f"{name}_gate_weight", nn.Parameter(torch.empty(heads, block, block)))
            self.register_parameter(f"{name}_gate_bias", nn.Parameter(torch.empty(heads, block)))

    def forward(self, signal, position_ids, valid, state):
        blocks = signal.flatten(0, 1).unflatten(-1, (self.heads, -1)).transpose(0, 1)

        def gate(weight, bias):
            return torch.baddbmm(bias[:, None], blocks, weight).transpose(0, 1).reshape_as(signal).sigmoid()

        entering = signal * gate(self.input_gate_weight, self.input_gate_bias)
        decay = -8 * gate(self.recurrent_gate_weight, self.recurrent_gate_bias) * F.softplus(self.recurrent_param)
        reset = position_ids.eq(0).unsqueeze(-1)
        retain = decay.exp().masked_fill(reset, 0)
        update = entering * (1 - (2 * decay).exp()).sqrt().masked_fill(reset, 1)
        if valid is not None:
            retain = retain.masked_fill(~valid[..., None], 1)
            update = update.masked_fill(~valid[..., None], 0)
        if state is None:
            state = torch.zeros_like(signal[:, 0], dtype=torch.float32)
        values = []
        for carry, value in zip(retain.float().unbind(1), update.float().unbind(1), strict=True):
            state = carry * state + value
            values.append(state.to(signal.dtype))
        return torch.stack(values, dim=1), state


class _GriffinRecurrent(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        hidden, width = config["hidden_size"], config["lru_width"]
        size = config["conv1d_width"]
        self.index = index
        self.activation = ACT2FN[config["hidden_activation"]]
        self.linear_x = packed_linear(config, hidden, width, group, True)
        self.linear_y = packed_linear(config, hidden, width, group, True)
        self.linear_out = packed_linear(config, width, hidden, group, True)
        self.conv_1d = nn.Conv1d(width, width, size, groups=width, padding=size - 1)
        self.rg_lru = _RealGatedLRU(width, config["attention_heads"])

    def segmented_convolution(self, signal, span, valid, cache):
        kernel = self.conv_1d.kernel_size[0]
        signal = signal.masked_fill(~valid[:, None, :], 0)
        joined = signal if cache is None else cache.update_conv_state(signal, self.index, conv_kernel_size=kernel)
        length = signal.size(-1)
        joined = F.pad(joined, (max(0, length + kernel - 1 - joined.size(-1)), 0))
        tiles = joined.unfold(-1, kernel, 1)[..., -length:, :]
        lags = torch.arange(kernel - 1, -1, -1, device=signal.device)
        tiles = tiles.masked_fill(lags > span[:, None, :, None], 0)
        values = torch.einsum("bctk,ck->bct", tiles.float(), self.conv_1d.weight[:, 0].float())
        return (values + self.conv_1d.bias.float()[None, :, None]).to(signal.dtype)

    def forward(self, x, positions, span, valid, cache):
        signal = self.linear_x(x).transpose(1, 2)
        if span is None:
            convolved = causal_depthwise(self.conv_1d, signal, cache, self.index)
        else:
            convolved = self.segmented_convolution(signal, span, valid, cache)
        state = cache.get_recurrent_state(self.index) if cache is not None else None
        values, state = self.rg_lru(convolved.transpose(1, 2), positions, valid, state)
        if cache is not None:
            cache.update_recurrent_state(state, self.index)
        return self.linear_out(values * self.activation(self.linear_y(x)))


class _GriffinLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        hidden, eps = config["hidden_size"], config["rms_norm_eps"]
        schedule = config["block_types"]
        self.recurrent = schedule[index % len(schedule)] == "recurrent"
        if self.recurrent:
            self.temporal_block = _GriffinRecurrent(config, index, group)
        else:
            self.temporal_block = _PartialRotaryAttention(config, index, heads, kv_heads, head_dim, group)
        self.temporal_pre_norm = _GemmaNorm(hidden, eps)
        self.channel_pre_norm = _GemmaNorm(hidden, eps)
        self.mlp = GatedMLP(
            hidden, config["intermediate_size"] // 2, bias=True, linear=partial(packed_linear, config, group_size=group),
        )
        self.activation = ACT2FN[config["hidden_activation"]]

    def forward(self, x, context, mask, _padding, cache):
        tables, positions, span, valid = context
        normalized = self.temporal_pre_norm(x)
        if self.recurrent:
            update = self.temporal_block(normalized, positions, span, valid, cache)
        else:
            update = self.temporal_block(normalized, tables, mask, cache)
        x = x + update
        return x + self.mlp(self.channel_pre_norm(x), self.activation)


class StandaloneRecurrentGemma(HybridDecoder):
    family = "recurrent_gemma"
    final_norm_name = "final_norm"
    cache_class = _GriffinCache
    layer_class = _GriffinLayer
    norm_class = _GemmaNorm
    checkpoint_export_key = staticmethod(lambda name: name.replace(".mlp.", ".mlp_block."))

    def __init__(self, config):
        settings = {
            "rms_norm_eps": 1e-6,
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_window_size": 2048,
            "conv1d_width": 4,
            "logits_soft_cap": 30.0,
            "tie_word_embeddings": True,
            "embeddings_scale_by_sqrt_dim": True,
            "block_types": ("recurrent", "recurrent", "attention"),
            **config,
            "attention_out_bias": True,
        }
        schedule = settings["block_types"]
        if not isinstance(schedule, (list, tuple)) or not schedule or any(
            block not in ("recurrent", "attention") for block in schedule
        ):
            raise ValueError("block_types must be a nonempty recurrent/attention schedule")
        if settings["hidden_activation"] not in ACT2FN:
            raise ValueError("Unsupported RecurrentGemma activation")
        if type(settings["embeddings_scale_by_sqrt_dim"]) is not bool:
            raise ValueError("embeddings_scale_by_sqrt_dim must be a boolean")
        width = _positive_int(settings.get("hidden_size"), "hidden_size")
        heads = _positive_int(settings.get("attention_heads"), "attention_heads")
        settings["lru_width"] = width if settings.get("lru_width") is None else settings["lru_width"]
        if _positive_int(settings["lru_width"], "lru_width") % heads:
            raise ValueError("lru_width must be divisible by num_attention_heads")
        if _positive_int(settings.get("intermediate_size"), "intermediate_size") % 2:
            raise ValueError("RecurrentGemma intermediate_size must be even")
        _positive_int(settings["conv1d_width"], "conv1d_width")
        window = _positive_int(settings["attention_window_size"], "attention_window_size")
        if settings.get("sliding_window", window) != window:
            raise ValueError("attention_window_size and sliding_window must match")
        settings["sliding_window"] = window
        if settings.get("layer_types") is not None:
            count = _positive_int(settings.get("layers_hidden"), "layers_hidden")
            kinds = {"recurrent": "linear_attention", "attention": "sliding_attention"}
            if list(settings.pop("layer_types")) != [kinds[schedule[i % len(schedule)]] for i in range(count)]:
                raise ValueError("layer_types must match the RecurrentGemma block schedule")
        cap = settings["logits_soft_cap"]
        self.logit_cap = _positive_float(cap, "logits_soft_cap") if cap else None
        super().__init__(settings)
        self.rotary_width = _partial_rotary_width(settings, self.head_dim, 0.5)

    def prepare_embeddings(self, hidden):
        if not self.config["embeddings_scale_by_sqrt_dim"]:
            return hidden
        scale = hidden.new_tensor(self.config["hidden_size"] ** 0.5, dtype=torch.bfloat16).to(hidden.dtype)
        return hidden * scale

    def project_logits(self, hidden):
        return softcap_logits(super().project_logits(hidden), self.logit_cap)

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype), position_ids, None, None

    def forward(self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *, inputs_embeds=None):
        tracked = isinstance(cache, _GriffinCache) and cache.next_position is not None
        padding = isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2
        paged = getattr(cache, "is_paged_dispatch_cache", False)
        segmented = not paged and (position_ids is not None or padding or tracked)
        inputs = inputs_embeds if input_ids is None else input_ids
        if segmented and position_ids is None and inputs is not None and inputs.ndim >= 2:
            start = cache.next_position if tracked else (cache.get_seq_length() if cache is not None else 0)
            if padding:
                valid = attention_mask[:, -inputs.size(1) :].bool()
                position_ids = (start + valid.long().cumsum(-1) - 1).masked_fill(~valid, -1)
            else:
                position_ids = start + torch.arange(inputs.size(1), device=inputs.device)[None, :]
        return super().forward(
            input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds, segmented=segmented,
        )

    def run_layers(self, x, input_ids, rotations, masks, cache, *, padding=None, segmented=False):
        if not segmented:
            return super().run_layers(x, input_ids, rotations, masks, cache, padding=padding)
        tables, positions, _, _ = rotations
        positions = positions.expand(x.size(0), -1)
        valid = positions.ge(0)
        if isinstance(padding, torch.Tensor) and padding.ndim == 2:
            valid = valid & padding[:, -x.size(1) :].bool()
        length = x.size(1)
        offset = cache.get_seq_length() if cache is not None else 0
        previous = cache.segment_start if isinstance(cache, _GriffinCache) and cache.segment_start is not None else 0
        queries = torch.arange(length, device=x.device)
        absolute = queries + offset
        starts = torch.where(positions.eq(0) & valid, absolute, previous).cummax(-1).values
        span = absolute - starts
        mask = masks[self.window]
        past = mask.size(-1) - length
        key_slots = torch.arange(-past, length, device=x.device)
        history = cache.valid_keys if isinstance(cache, _GriffinCache) else None
        if history is None:
            history = valid.new_ones(valid.size(0), past)
        key_valid = torch.cat((history, valid), dim=-1)
        allowed = (queries[:, None] - key_slots <= span[:, :, None])[:, None] & key_valid[:, None, None, :]
        masks[self.window] = mask & allowed if mask.dtype == torch.bool else mask.masked_fill(~allowed, -torch.inf)
        output = super().run_layers(x, input_ids, (tables, positions, span, valid), masks, cache)
        if isinstance(cache, _GriffinCache):
            cache.segment_start = starts[:, -1:].clone()
            last = queries.masked_fill(~valid, -1).amax(-1, keepdim=True)
            start = cache.next_position if cache.next_position is not None else offset
            cache.next_position = torch.where(last >= 0, positions.gather(-1, last.clamp_min(0)) + 1, start)
            cache.valid_keys = key_valid[:, max(0, key_valid.size(-1) - self.window + 1) :].clone()
        return output
