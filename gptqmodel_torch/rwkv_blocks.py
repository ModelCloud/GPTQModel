# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RWKV-4 tensor blocks shared by the integrated and standalone decoder."""

import torch
from torch import nn


def shifted(x, last):
    first = torch.zeros_like(x[:, :1]) if last is None else last[:, None].to(x.dtype)
    return torch.cat((first, x[:, :-1]), dim=1)


class TimeMix(nn.Module):
    def __init__(self, config, linear=nn.Linear):
        super().__init__()
        d, a = config.hidden_size, config.attention_hidden_size
        self.time_decay = nn.Parameter(torch.zeros(a))
        self.time_first = nn.Parameter(torch.zeros(a))
        for name in ("key", "value", "receptance"):
            setattr(self, "time_mix_" + name, nn.Parameter(torch.full((1, 1, d), 0.5)))
            setattr(self, name, linear(d, a, bias=False))
        self.output = linear(a, d, bias=False)

    def forward(self, x, state):
        prior = shifted(x, state[1] if state is not None else None)
        k = self.key(torch.lerp(prior, x, self.time_mix_key)).float()
        v = self.value(torch.lerp(prior, x, self.time_mix_value)).float()
        gate = self.receptance(torch.lerp(prior, x, self.time_mix_receptance)).sigmoid()
        if state is None:
            numerator = torch.zeros_like(k[:, 0])
            denominator = torch.zeros_like(numerator)
            log_scale = torch.full_like(numerator, -1e30)
        else:
            numerator, denominator, log_scale = state[2:]
        decay = -self.time_decay.float().exp()
        values = []
        for key, value in zip(k.unbind(1), v.unbind(1)):
            biased = key + self.time_first.float()
            scale = torch.maximum(log_scale, biased)
            a, b = (log_scale - scale).exp(), (biased - scale).exp()
            values.append((numerator * a + value * b) / (denominator * a + b))
            previous = log_scale + decay
            log_scale = torch.maximum(previous, key)
            a, b = (previous - log_scale).exp(), (key - log_scale).exp()
            numerator, denominator = numerator * a + value * b, denominator * a + b
        x = self.output(torch.stack(values, dim=1).to(gate.dtype) * gate)
        return x, (numerator, denominator, log_scale)


class ChannelMix(nn.Module):
    def __init__(self, config, linear=nn.Linear):
        super().__init__()
        d, f = config.hidden_size, config.intermediate_size
        self.time_mix_key = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.time_mix_receptance = nn.Parameter(torch.full((1, 1, d), 0.5))
        self.key = linear(d, f, bias=False)
        self.value = linear(f, d, bias=False)
        self.receptance = linear(d, d, bias=False)

    def forward(self, x, last):
        previous = shifted(x, last)
        k = self.key(torch.lerp(previous, x, self.time_mix_key)).relu().square()
        gate = self.receptance(torch.lerp(previous, x, self.time_mix_receptance)).sigmoid()
        return self.value(k) * gate


class RwkvBlock(nn.Module):
    def __init__(self, config, index, linear=nn.Linear):
        super().__init__()
        if index == 0:
            self.pre_ln = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.ln1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.ln2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.attention = TimeMix(config, linear)
        self.feed_forward = ChannelMix(config, linear)
        self.rescale_every = config.rescale_every
        self.index = index

    def forward(self, hidden_states, state=None, **kwargs):
        if hasattr(self, "pre_ln"):
            hidden_states = self.pre_ln(hidden_states)
        scale = 1.0
        if not self.training and self.rescale_every > 0:
            scale = 2.0 ** -(self.index // self.rescale_every)
        a = self.ln1(hidden_states)
        mixed, recurrent = self.attention(a, state)
        x = hidden_states + mixed * scale
        f = self.ln2(x)
        x = x + self.feed_forward(f, state[0] if state is not None else None) * scale
        if not self.training and self.rescale_every > 0 and (self.index + 1) % self.rescale_every == 0:
            x = x * 0.5
        return x, (f[:, -1], a[:, -1], *recurrent), mixed * scale
