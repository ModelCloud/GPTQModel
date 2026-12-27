# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 3n AltUp, Laurel, activation sparsity and multi-stream layer update."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .gemma import GemmaScaledRMSNorm


class Gemma3nRMSNorm(GemmaScaledRMSNorm):
    def __init__(self, size, eps=1e-6, with_scale=True):
        super().__init__(size, eps, with_scale)


class Gemma3nTextMLP(nn.Module):
    def __init__(self, config, layer_idx, *, linear=nn.Linear):
        super().__init__()
        # Keep the constructor inputs so the loader can rebuild this module's
        # non-persistent ``std_multiplier`` buffer from a CPU template when the
        # shell was built on meta and the checkpoint does not own the buffer.
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size[layer_idx]
        self.activation_sparsity = config.activation_sparsity_pattern[layer_idx]
        self.register_buffer("std_multiplier", self.quantile(), persistent=False)
        self.gate = linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up = linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down = linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_activation]

    def rebuild_non_persistent_buffers(self):
        return {"std_multiplier": self.quantile(device="cpu")}

    def quantile(self, device=None):
        return torch.special.ndtri(torch.tensor(self.activation_sparsity, device=device, dtype=torch.float32))

    def forward(self, hidden_states):
        gate = self.gate(hidden_states)
        if self.activation_sparsity > 0:
            threshold = gate.mean(-1, keepdim=True) + gate.std(-1, correction=0, keepdim=True) * self.std_multiplier
            gate = (gate - threshold).relu()
        return self.down(self.act_fn(gate) * self.up(hidden_states))


class Gemma3nTextAltUp(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        count = config.altup.inputs
        self.correct_output_scale = nn.Parameter(torch.zeros(config.hidden_size))
        self.correction_coefs = nn.Linear(count, count, bias=False)
        self.prediction_coefs = nn.Linear(count, count * count, bias=False)
        self.modality_router = nn.Linear(config.hidden_size, count, bias=False)
        self.router_norm = Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.register_buffer("router_input_scale", torch.tensor(1 / config.hidden_size), persistent=False)

    def rebuild_non_persistent_buffers(self):
        return {
            "router_input_scale": torch.tensor(1 / self.config.hidden_size),
        }

    def compute_router_modalities(self, x):
        return self.modality_router(self.router_norm(x) * self.router_input_scale).tanh()

    def predict(self, hidden_states):
        count = self.config.altup.inputs
        router = self.compute_router_modalities(hidden_states[self.config.altup.active_index])
        if self.training and self.config.altup.coefficient_clip is not None:
            with torch.no_grad():
                self.prediction_coefs.weight.clamp_(-self.config.altup.coefficient_clip, self.config.altup.coefficient_clip)
        mixing = self.prediction_coefs(router).unflatten(-1, (count, count)).transpose(-1, -2)
        return (hidden_states.movedim(0, -1) @ mixing).movedim(-1, 0) + hidden_states

    def correct(self, predictions, activated):
        router = self.compute_router_modalities(activated)
        weights = self.correction_coefs.weight
        if self.training and self.config.altup.coefficient_clip is not None:
            weights = weights.clamp(-self.config.altup.coefficient_clip, self.config.altup.coefficient_clip)
        mixing = (F.linear(router, weights) + 1).movedim(-1, 0).unsqueeze(-1)
        return (activated - predictions[self.config.altup.active_index]) * mixing + predictions

    def scale_corrected_output(self, corrected):
        return corrected * self.correct_output_scale

    def forward(self, corrected):
        return self.scale_corrected_output(corrected)


class Gemma3nTextLaurelBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear_left = nn.Linear(config.hidden_size, config.laurel_rank, bias=False)
        self.linear_right = nn.Linear(config.laurel_rank, config.hidden_size, bias=False)
        self.post_laurel_norm = Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states):
        return hidden_states + self.post_laurel_norm(self.linear_right(self.linear_left(hidden_states)))


def decoder_step(self, hidden_states, per_layer_input, attend):
    predicted = self.altup.predict(hidden_states)
    active = predicted[self.config.altup.active_index]
    normalized = self.input_layernorm(active)
    side = self.laurel(normalized)
    attention = attend(normalized)
    active = (active + self.post_attention_layernorm(attention) + side) / math.sqrt(2)
    active = active + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(active)))
    corrected = self.altup.correct(predicted, active)
    branch = corrected[self.config.altup.active_index]
    if self.config.altup.correct_scale:
        branch = self.altup.scale_corrected_output(branch)
    branch = self.act_fn(self.per_layer_input_gate(branch)) * per_layer_input
    addition = self.post_per_layer_input_norm(self.per_layer_projection(branch))
    return torch.cat((corrected[:1], corrected[1:] + addition), dim=0)


def match_magnitude(projection, reference):
    magnitude = reference.square().mean(-1, keepdim=True).pow(0.5)
    return projection * magnitude / projection.square().mean(-1, keepdim=True).clamp_min(1e-5).sqrt()
