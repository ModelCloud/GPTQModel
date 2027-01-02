# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Switch Transformers sparse MLPs over the native T5 attention and stacks."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..t5.modeling import T5MLP, T5Decoder, T5Encoder, T5ForConditionalGeneration, T5Layer, T5Model
from .configuration import SwitchStackConfig, SwitchTransformersConfig


class SwitchRouter(nn.Linear):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.num_experts, bias=config.router_bias)
        self.expert_capacity = config.expert_capacity
        self.compute_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
            config.router_dtype
        ]
        self.jitter_noise = config.router_jitter_noise

    def forward(self, states):
        # Select in live activation precision after the higher-precision softmax,
        # matching the released routing rule, including ties after rounding.
        values = states.to(self.compute_dtype)
        if self.training and self.jitter_noise:
            values = values * torch.empty_like(values).uniform_(1 - self.jitter_noise, 1 + self.jitter_noise)
        bias = None if self.bias is None else self.bias.to(self.compute_dtype)
        with torch.autocast(states.device.type, enabled=False):
            logits = F.linear(values, self.weight.to(self.compute_dtype), bias)
            probabilities = logits.softmax(dim=-1).to(states.dtype)
        confidence, winners = probabilities.max(dim=-1)
        assignments = F.one_hot(winners, num_classes=self.out_features)
        accepted = assignments.cumsum(dim=-2).gather(-1, winners.unsqueeze(-1)).squeeze(-1) <= self.expert_capacity
        return winners.masked_fill(~accepted, -1), confidence


class SwitchSparseMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = SwitchRouter(config)
        self.experts = nn.ModuleList(T5MLP(config) for _ in range(config.num_experts))

    def forward(self, states):
        experts, confidence = self.router(states)
        outputs = torch.zeros_like(states)
        for index, expert in enumerate(self.experts):
            batch_rows, positions = (experts == index).nonzero(as_tuple=True)
            if positions.numel():
                updates = expert(states[batch_rows, positions]) * confidence[batch_rows, positions, None]
                outputs[batch_rows, positions] = updates.to(outputs.dtype)
        return outputs


class SwitchLayer(T5Layer):
    def _build_mlp(self, config, index):
        if config.is_sparse(index):
            return SwitchSparseMLP(config)
        return super()._build_mlp(config, index)


class SwitchEncoder(T5Encoder):
    config_class = SwitchStackConfig
    _layer_class = SwitchLayer


class SwitchDecoder(T5Decoder):
    config_class = SwitchStackConfig
    _layer_class = SwitchLayer


class SwitchTransformersModel(T5Model):
    _keys_to_ignore_on_load_unexpected = [r"^lm_head\.weight$"]
    config_class = SwitchTransformersConfig
    no_split_modules = ["SwitchLayer"]
    _encoder_class = SwitchEncoder
    _decoder_class = SwitchDecoder


class SwitchTransformersForConditionalGeneration(T5ForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = SwitchTransformersConfig
    no_split_modules = ["SwitchLayer"]
    _encoder_class = SwitchEncoder
    _decoder_class = SwitchDecoder
