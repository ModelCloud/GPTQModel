# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Expert dispatch and initialization must survive class and module relocation."""

import torch
from torch import nn

from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
from gptqmodel.models.ports.runtime.model_base import ModelBase
from gptqmodel_torch.init_state import mark_initialized


def test_expert_default_uses_owner_even_when_modules_are_shared():
    class NewHead(Qwen3MoeForCausalLM):
        pass

    class DenseSibling(ModelBase):
        __module__ = Qwen3MoeForCausalLM.__module__

    class RoutedSibling(DenseSibling):
        supports_experts = True

    assert NewHead.supports_experts
    assert DenseSibling(LlamaConfig()).config.resolved_experts == "eager"
    assert RoutedSibling(LlamaConfig()).config.resolved_experts == "grouped_mm"


def test_gain_trait_controls_only_unloaded_parameters():
    class UnrelatedRMSNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.full((4,), 7.0))
            self.bias = nn.Parameter(torch.full((4,), 3.0))
            mark_initialized(self.bias)

    class Gain(UnrelatedRMSNorm):
        initialize_unit_gain = True

    owner = ModelBase(LlamaConfig())
    for layer, expected in [(UnrelatedRMSNorm(), 7.0), (Gain(), 1.0)]:
        owner._init_weights(layer)
        assert layer.weight.tolist() == [expected] * 4
        assert layer.bias.tolist() == [3.0] * 4


def test_rotary_pair_declares_its_initialization():
    class Frequencies(nn.Module):
        initialize_rotary_pair = True
        rope_type = "default"
        config = LlamaConfig()

        def __init__(self):
            super().__init__()
            self.register_buffer("inv_freq", torch.zeros(3))
            self.register_buffer("original_inv_freq", torch.zeros(3))

        def compute_default_rope_parameters(self, config):
            return torch.arange(3, dtype=torch.float32), 1.0

    owner = ModelBase(LlamaConfig())
    pair = Frequencies()
    owner._init_weights(pair)
    assert pair.inv_freq.tolist() == [0.0, 1.0, 2.0]
    assert torch.equal(pair.inv_freq, pair.original_inv_freq)
