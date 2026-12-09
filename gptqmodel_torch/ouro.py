# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ouro recurrent decoding with one KV slot per physical layer and recurrent pass."""

import math

import torch
from torch import nn

from .llama import _Layer, _StandaloneDecoder
from .model_config import _positive_int
from .outputs import DecoderOutput


def _ouro_config(config):
    settings = {
        "total_ut_steps": 4, "early_exit_threshold": 1.0, "rope_theta": 10000.0,
        **config, "attention_bias": False, "mlp_bias": False,
    }
    if any(config.get(name) for name in ("attention_bias", "mlp_bias")):
        raise ValueError("Ouro requires bias-free decoder projections")
    depth = _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers")
    _positive_int(settings["total_ut_steps"], "total_ut_steps")
    if settings.get("use_sliding_window"):
        settings.setdefault("sliding_window", 4096)
    else:
        settings["sliding_window"] = None
    if settings.get("layer_types") is None:
        start = settings.get("max_window_layers", 28)
        if type(start) is not int or start < 0:
            raise ValueError("Ouro max_window_layers must be a nonnegative integer")
        settings["layer_types"] = [
            "sliding_attention" if settings["sliding_window"] and layer >= start else "full_attention"
            for layer in range(depth)
        ]
    return settings


class _OuroLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        width, eps = config["hidden_size"], config.get("rms_norm_eps", 1e-6)
        self.input_layernorm_2 = self.norm_class(width, eps)
        self.post_attention_layernorm_2 = self.norm_class(width, eps)

    def forward(self, hidden, rotations, mask, cache, *, slot):
        attention = self.self_attn(self.input_layernorm(hidden), rotations, mask, cache, cache_slot=slot)
        hidden = hidden + self.input_layernorm_2(attention)
        return hidden + self.post_attention_layernorm_2(self.mlp(self.post_attention_layernorm(hidden)))


class StandaloneOuro(_StandaloneDecoder):
    family = "ouro"
    layer_class = _OuroLayer

    def __init__(self, config):
        settings = _ouro_config(config)
        super().__init__(settings)
        self.steps = settings["total_ut_steps"]
        self.layer_windows *= self.steps
        self.model.early_exit_gate = nn.Linear(settings["hidden_size"], 1)

    def run_layers(self, hidden, input_ids, rotations, masks, cache, *,
                   exit_at_step=None, exit_threshold=None, use_weighted_exit=False):
        if exit_at_step is None:
            exit_at_step = self.config.get("early_exit_step")
        if exit_threshold is None:
            exit_threshold = self.config["early_exit_threshold"]
        if exit_threshold is not None and (type(exit_threshold) not in (int, float) or not math.isfinite(exit_threshold)):
            raise ValueError("Ouro exit_threshold must be a finite number")
        if exit_at_step is not None and type(exit_at_step) is not int:
            raise ValueError("Ouro exit_at_step must be an integer")
        explicit = exit_at_step is not None and 0 <= exit_at_step < self.steps
        track_exits = not explicit and (exit_threshold is not None or use_weighted_exit)
        states = []
        depth = len(self.model.layers)
        for step in range(self.steps):
            for index, layer in enumerate(self.model.layers):
                slot = step * depth + index
                hidden = layer(hidden, rotations, masks[self.layer_windows[slot]], cache, slot=slot)
            hidden = self.model.norm(hidden)
            if track_exits or (explicit and step == exit_at_step):
                states.append(hidden)
        if not track_exits:
            return self.project_logits(states[0] if explicit else hidden)

        remaining = torch.ones_like(hidden[..., :1])
        probabilities = []
        for state in states[:-1]:
            rate = self.model.early_exit_gate(state).sigmoid()
            probabilities.append(rate * remaining)
            remaining = remaining * (1.0 - rate)
        probabilities.append(remaining)
        if exit_threshold is None:
            logits = self.project_logits(states[0]) * probabilities[0]
            for state, probability in zip(states[1:], probabilities[1:], strict=True):
                logits = logits + self.project_logits(state) * probability
            return logits
        passed = torch.cat(probabilities, dim=-1).cumsum(-1) >= exit_threshold
        selected = torch.where(passed.any(-1), passed.float().argmax(-1), self.steps - 1)
        selected = selected[..., None, None].expand(-1, -1, 1, hidden.size(-1))
        return self.project_logits(torch.stack(states, dim=2).gather(2, selected).squeeze(2))

    def finalize_layers(self, logits, cache):
        return DecoderOutput(logits, cache)
