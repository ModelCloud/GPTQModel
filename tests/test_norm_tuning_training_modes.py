# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.quantization.config import NormConfig
from gptqmodel.quantization.norm_tuning import tune_norm_params


@pytest.mark.parametrize("fail", [False, True])
def test_norm_tuning_restores_mixed_child_training_modes(fail):

    torch.manual_seed(8261)
    teacher = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4, attention_dropout=0.2,
    )).eval()
    student = copy.deepcopy(teacher)
    with torch.no_grad():
        student.model.norm.weight[::2].mul_(1.2)
    batches = [{"input_ids": torch.tensor([[1, 2, 3, 4]])}]
    student.train()
    teacher.train()
    student.model.layers[0].self_attn.eval()
    teacher.model.layers[0].self_attn.eval()
    modes = [(module, module.training) for root in (student, teacher) for module in root.modules()]
    observed = []

    def check_eval(module, _inputs):
        observed.append(module.training)
        if fail:
            raise RuntimeError("teacher forward interrupted")

    handle = teacher.model.layers[0].self_attn.register_forward_pre_hook(check_eval)
    try:
        config = NormConfig(teacher=teacher, steps=1)
        if fail:
            with pytest.raises(RuntimeError, match="teacher forward interrupted"):
                tune_norm_params(student, teacher, batches, ["model.norm"], config)
        else:
            result = tune_norm_params(student, teacher, batches, ["model.norm"], config)
            assert result["skipped_steps"] == 0
            assert student.model.norm.weight[0] != 1.2
    finally:
        handle.remove()

    assert observed == [False]
    assert [(module, module.training) for module, _ in modes] == modes

