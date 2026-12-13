# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
from torch import nn

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.quantization import norm_tuning
from gptqmodel.quantization.config import NormConfig
from gptqmodel.quantization.norm_tuning import tune_norm_params


class ExternalTeacher(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def forward(self, **kwargs):
        return self.model(**kwargs)


@pytest.mark.parametrize("batch_count,limit,expected_calls", [(1, None, 1), (2, None, 3), (1, 1, 5)])
def test_norm_tuning_reuses_native_teacher_target_without_changing_training(monkeypatch, batch_count, limit, expected_calls):
    if limit is not None:
        monkeypatch.setattr(norm_tuning, "_TEACHER_TARGET_MAX_BYTES", limit)
    torch.manual_seed(8261)
    teacher = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4,
    )).eval()
    student = copy.deepcopy(teacher)
    with torch.no_grad():
        student.model.norm.weight[::2].mul_(1.2)
    control = copy.deepcopy(student)
    batches = [{"input_ids": torch.tensor([[1, 2, 3, 4]])}]
    if batch_count == 2:
        batches.append({"input_ids": torch.tensor([[5, 6, 7, 8]])})
    calls = []
    handle = teacher.register_forward_hook(lambda *_: calls.append(1))
    try:
        reused = tune_norm_params(student, teacher, batches, ["model.norm"],
                                  NormConfig(teacher=teacher, steps=5))
        reused_calls = len(calls)
        calls.clear()
        external = ExternalTeacher(teacher)
        baseline = tune_norm_params(control, external, batches, ["model.norm"],
                                    NormConfig(teacher=external, steps=5))
    finally:
        handle.remove()
    assert len(calls) == 5
    assert reused_calls == expected_calls
    assert reused["history"] == baseline["history"]
    torch.testing.assert_close(student.model.norm.weight, control.model.norm.weight, rtol=0, atol=0)
    assert student.model.norm.weight[0] != 1.2
