# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy
import sys

import pytest
import torch

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.quantization.config import NormConfig
from gptqmodel.quantization.norm_tuning import tune_norm_params


@pytest.mark.parametrize("strength,expected_backwards", [(0.0, 3), (0.1, 6)])
def test_norm_tuning_runs_regularizer_backward_only_if_enabled(strength, expected_backwards):
    torch.manual_seed(193)
    teacher = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1,
    )).eval()
    student = copy.deepcopy(teacher)
    with torch.no_grad():
        student.model.norm.weight[::2].mul_(1.2)
    baseline = student.model.norm.weight.detach().clone()
    batches = [{"input_ids": torch.arange(8).reshape(2, 4)}]
    backwards = []

    def observe(frame, event, _result):
        if (event == "call"
                and frame.f_code is torch.Tensor.backward.__code__
                and frame.f_back.f_code is tune_norm_params.__code__):
            backwards.append(1)

    old_profile = sys.getprofile()
    sys.setprofile(observe)
    try:
        result = tune_norm_params(student, teacher, batches, ["model.norm"],
                                  NormConfig(teacher=teacher, steps=3, reg=strength))
    finally:
        sys.setprofile(old_profile)

    assert result["skipped_steps"] == 0
    assert not torch.equal(student.model.norm.weight, baseline)
    assert result["history"][-1]["penalty"] > 0
    assert len(backwards) == expected_backwards
