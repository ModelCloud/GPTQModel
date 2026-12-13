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


@pytest.mark.parametrize("batch_count,limit,expected_calls", [(1, None, 1), (2, None, 2), (1, 1, 5)])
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_norm_tuning_transfers_each_student_calibration_input_once():
    torch.manual_seed(8261)
    teacher = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1,
    )).cuda().eval()
    student = copy.deepcopy(teacher)
    with torch.no_grad():
        student.model.norm.weight[::2].mul_(1.2)
    control = copy.deepcopy(student)
    input_ids = torch.arange(29).reshape(1, 29)
    mask = (input_ids != 28).long()
    batches = [{"input_ids": input_ids, "attention_mask": mask}]
    device_batches = [{"input_ids": input_ids.cuda(), "attention_mask": mask.cuda()}]
    steps = 4
    config = NormConfig(teacher=teacher, steps=steps, reg=0)
    baseline = tune_norm_params(control, teacher, device_batches, ["model.norm"], config)
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
    ]) as profile:
        result = tune_norm_params(student, teacher, batches, ["model.norm"], config)
    copies = [event for event in profile.events() if "Memcpy HtoD" in event.name]
    assert len(copies) == 2 * steps
    assert result["history"] == baseline["history"]
    torch.testing.assert_close(student.model.norm.weight, control.model.norm.weight, rtol=0, atol=0)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")),
])
def test_norm_tuning_preserves_callers_torch_rng_and_training_trajectory(device):

    torch.manual_seed(8261)
    teacher = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4, attention_dropout=0.2,
    )).to(device).eval()
    student = copy.deepcopy(teacher)
    with torch.no_grad():
        student.model.norm.weight[::2].mul_(1.2)
    batches = [{"input_ids": torch.tensor([[1, 2, 3, 4]])}]
    control = copy.deepcopy(student)
    batches.append({"input_ids": torch.tensor([[5, 6, 7, 8]])})
    config = NormConfig(teacher=teacher, steps=3, seed=17)

    torch.manual_seed(9911)
    expected_state = torch.random.get_rng_state()
    expected_cuda_state = torch.cuda.get_rng_state() if device == "cuda" else None
    first = tune_norm_params(student, teacher, batches, ["model.norm"], config)
    actual_state = torch.random.get_rng_state()
    actual_cuda_state = torch.cuda.get_rng_state() if device == "cuda" else None

    torch.manual_seed(123)
    second = tune_norm_params(control, teacher, batches, ["model.norm"], config)
    assert first["history"] == second["history"]
    torch.testing.assert_close(student.model.norm.weight, control.model.norm.weight, rtol=0, atol=0)
    assert student.model.norm.weight[0] != 1.2
    assert torch.equal(actual_state, expected_state)

    if device == "cuda":
        assert torch.equal(actual_cuda_state, expected_cuda_state)


@pytest.mark.parametrize("limit,expected_calls", [(1536, 3), (1024, 4), (512, 5), (511, 9)])
def test_norm_tuning_reuses_nonconsecutive_targets_with_an_aggregate_budget(monkeypatch, limit, expected_calls):
    monkeypatch.setattr(norm_tuning, "_TEACHER_TARGET_MAX_BYTES", limit)
    torch.manual_seed(171)
    teacher = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1,
    )).eval()
    student = copy.deepcopy(teacher)
    with torch.no_grad():
        student.model.norm.weight[::2].mul_(1.2)
    control = copy.deepcopy(student)
    batches = [{"input_ids": torch.arange(i * 4, (i + 1) * 4).reshape(1, 4)} for i in range(3)]
    calls = []
    handle = teacher.register_forward_hook(lambda *_: calls.append(1))
    try:
        # Seed 2 chooses indices [0, 0, 0, 1, 0, 2, 2, 1, 1].
        reused = tune_norm_params(student, teacher, batches, ["model.norm"],
                                  NormConfig(teacher=teacher, steps=9, seed=2))
        assert len(calls) == expected_calls
        external = ExternalTeacher(teacher)
        expected = tune_norm_params(control, external, batches, ["model.norm"],
                                    NormConfig(teacher=external, steps=9, seed=2))
    finally:
        handle.remove()
    assert reused["history"] == expected["history"]
    torch.testing.assert_close(student.model.norm.weight, control.model.norm.weight, rtol=0, atol=0)
