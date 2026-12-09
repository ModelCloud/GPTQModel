# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mamba2 checkpoint projections around the grouped state-space duality scan."""

import math

import torch
from torch import nn

from .llama import _positive_int, packed_linear
from .mamba import StandaloneMamba, _convolve
from .mamba2_ops import gated_rms_norm, selective_scan


class _Mixer(nn.Module):
    @classmethod
    def from_hybrid_config(cls, config, index, group, *, default_head_dim="auto"):
        width = config["hidden_size"] * config.get("mamba_expand", 2)
        heads = _positive_int(config.get("mamba_n_heads", 128), "mamba_n_heads")
        head_dim = config.get("mamba_d_head", default_head_dim)
        return cls(
            {
                **config,
                "intermediate_size": width,
                "num_heads": heads,
                "head_dim": width // heads if head_dim == "auto" else head_dim,
                "n_groups": config.get("mamba_n_groups", 1),
                "state_size": config.get("mamba_d_state", 256),
                "conv_kernel": config.get("mamba_d_conv", 4),
                "chunk_size": config.get("mamba_chunk_size", 256),
                "time_step_limit": config.get("time_step_limit") or (0.0, math.inf),
                "layer_norm_epsilon": config["rms_norm_eps"],
                "use_bias": config.get("mamba_proj_bias", False),
                "use_conv_bias": config.get("mamba_conv_bias", True),
            },
            index,
            group,
        )

    def __init__(self, config, index, group):
        super().__init__()
        self.index = index
        self.heads = config["num_heads"]
        self.head_dim = config["head_dim"]
        self.groups = config["n_groups"]
        self.chunk_size = config["chunk_size"]
        for name in ("num_heads", "n_groups", "head_dim", "chunk_size"):
            _positive_int(config[name], name)
        width = self.width = config["intermediate_size"]
        if self.heads * config["head_dim"] != width or self.heads % self.groups:
            raise ValueError("Mamba2 heads must span the intermediate width and divide evenly into groups")
        bounds = config["time_step_limit"]
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError("Invalid Mamba2 time_step_limit")
        lower, upper = bounds
        if upper == {"__float__": "Infinity"}:
            upper = math.inf
        if (
            type(lower) not in (int, float) or type(upper) not in (int, float)
            or not math.isfinite(lower) or not 0 <= lower <= upper
        ):
            raise ValueError("Invalid Mamba2 time_step_limit")
        self.bounds = lower, upper
        self.epsilon = config["layer_norm_epsilon"]
        self.state_width = self.groups * config["state_size"]
        channels = self.width + 2 * self.state_width
        kernel = config["conv_kernel"]
        hidden = config["hidden_size"]
        self.in_proj = packed_linear(config, hidden, width + channels + self.heads, group, config["use_bias"])
        self.conv1d = nn.Conv1d(
            channels, channels, kernel, padding=kernel - 1, groups=channels, bias=config["use_conv_bias"]
        )
        self.dt_bias = nn.Parameter(torch.empty(self.heads))
        self.A_log = nn.Parameter(torch.empty(self.heads))
        self.D = nn.Parameter(torch.empty(self.heads))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.empty(width))
        self.out_proj = packed_linear(config, width, hidden, group, config.get("out_proj_bias", config["use_bias"]))

    def project_input(self, hidden):
        return self.in_proj(hidden)

    def gate_output(self, y, gate):
        return gated_rms_norm(y, gate, self.norm.weight, self.width // self.groups, self.epsilon)

    def forward(self, hidden, mask, cache):
        gate, signal, dt = self.project_input(hidden if mask is None else hidden * mask).split(
            (self.width, self.conv1d.in_channels, self.heads), dim=-1
        )
        signal = _convolve(self.conv1d, signal, mask, cache, self.index)
        x, b, c = signal.split((self.width, self.state_width, self.state_width), dim=-1)
        previous = cache.get_recurrent_state(self.index) if cache is not None else None
        y, state = selective_scan(
            x,
            b,
            c,
            dt,
            self.dt_bias,
            self.A_log,
            self.D,
            self.heads,
            self.head_dim,
            self.groups,
            self.bounds,
            self.chunk_size,
            previous,
        )
        if cache is not None:
            cache.update_recurrent_state(state, self.index)
        y = y.flatten(-2).to(hidden.dtype)
        return self.out_proj(self.gate_output(y, gate))


class StandaloneMamba2(StandaloneMamba):
    family = "mamba2"
    architecture = "Mamba2ForCausalLM"
    mixer = _Mixer
    defaults = {
        "vocab_size": 32768,
        "hidden_size": 4096,
        "num_hidden_layers": 64,
        "state_size": 128,
        "num_heads": 128,
        "head_dim": 64,
        "n_groups": 8,
        "chunk_size": 256,
        "tie_word_embeddings": False,
        "time_step_limit": (0.0, math.inf),
    }
