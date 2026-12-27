# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.quantization.config import NormConfig
from gptqmodel.quantization.norm_tuning import tune_norm_params
from tests.accelerator_gates import requires_nvidia_cuda


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")),
]


@pytest.mark.parametrize("device", DEVICES)
def test_identical_native_teacher_and_student_remain_at_zero_divergence(device):
    torch.manual_seed(171)
    config = LlamaConfig(
        vocab_size=31, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=False,
    )
    teacher = LlamaForCausalLM(config).to(device).eval()
    student = copy.deepcopy(teacher)
    tokens = torch.arange(8).reshape(2, 4)
    with torch.no_grad():
        initial_logits = teacher(tokens.to(device), use_cache=False).logits
        torch.testing.assert_close(student(tokens.to(device), use_cache=False).logits, initial_logits, rtol=0, atol=0)
    before = student.model.norm.weight.detach().clone()

    result = tune_norm_params(student, teacher, [{"input_ids": tokens}], ["model.norm"],
                              NormConfig(teacher=teacher, steps=4, lr=0.05, reg=0))
    assert [entry["kl"] for entry in result["history"]] == [0.0] * 4
    assert result["skipped_steps"] == 0
    torch.testing.assert_close(student.model.norm.weight, before, rtol=0, atol=0)


class MaskedLogitsTeacher(LlamaForCausalLM):
    def forward(self, *args, attention_mask=None, **kwargs):
        output = super().forward(*args, attention_mask=attention_mask, **kwargs)
        output.logits = output.logits.masked_fill(~attention_mask.bool().unsqueeze(-1), float("nan"))
        return output


@pytest.mark.parametrize("device", DEVICES)
def test_undefined_teacher_padding_logits_do_not_skip_the_attended_update(device):
    torch.manual_seed(193)
    config = LlamaConfig(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1,
    )
    teacher = MaskedLogitsTeacher(config).to(device).eval()
    student = LlamaForCausalLM(config).to(device).eval()
    control = copy.deepcopy(student)
    before = student.model.norm.weight.detach().clone()
    padded = {"input_ids": torch.tensor([[3, 1, 2, 0, 0]]),
              "attention_mask": torch.tensor([[1, 1, 1, 0, 0]])}
    unpadded = {key: value[:, :3] for key, value in padded.items()}
    tuning = NormConfig(teacher=teacher, steps=1, reg=0)

    expected = tune_norm_params(control, teacher, [unpadded], ["model.norm"], tuning)
    actual = tune_norm_params(student, teacher, [padded], ["model.norm"], tuning)

    assert actual["skipped_steps"] == expected["skipped_steps"] == 0
    assert actual["history"][0]["kl"] == pytest.approx(expected["history"][0]["kl"], abs=1e-7)
    assert not torch.equal(student.model.norm.weight, before)
    torch.testing.assert_close(student.model.norm.weight, control.model.norm.weight, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device", DEVICES)
def test_distillation_backward_matches_fp64_probability_difference(device):
    from gptqmodel.quantization.norm_tuning import _TokenKLDivergence

    teacher_logits = torch.arange(18, dtype=torch.float32, device=device).reshape(2, 3, 3) / 7
    student_logits = (teacher_logits.flip(-1) / 3).detach().requires_grad_()
    valid = torch.tensor([[True, False, True], [True, True, False]], device=device)
    token_weights = torch.tensor([[0.5, 0.25, 0.5], [0.25, 0.75, 0.5]], device=device)
    target = teacher_logits.log_softmax(-1)
    per_token = _TokenKLDivergence.apply(student_logits, target, valid)
    (per_token * token_weights).sum().backward()

    exact = student_logits.detach().double().softmax(-1) - teacher_logits.double().softmax(-1)
    exact *= (token_weights * valid).unsqueeze(-1)
    torch.testing.assert_close(student_logits.grad, exact.float(), rtol=2e-6, atol=5e-8)
    assert torch.count_nonzero(student_logits.grad[~valid]) == 0
