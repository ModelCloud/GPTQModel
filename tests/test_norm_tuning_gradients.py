# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy
import sys

import pytest
import torch

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.quantization.config import NormConfig
from gptqmodel.quantization.norm_tuning import tune_norm_params


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_norm_tuning_checks_finite_gradients_once_per_device():
    torch.manual_seed(8261)
    teacher = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4,
    )).cuda().eval()
    student = copy.deepcopy(teacher)
    names = ["model.layers.0.input_layernorm", "model.layers.0.post_attention_layernorm", "model.norm"]
    params = [student.get_submodule(name).weight for name in names]
    with torch.no_grad():
        for param in params:
            param[::2].mul_(1.2)
    original = [param.detach().clone() for param in params]
    batches = [{"input_ids": torch.tensor([[1, 2, 3, 4]])}]
    config = NormConfig(teacher=teacher, steps=1)

    class CountTuningScalarReads(torch.overrides.TorchFunctionMode):
        reads = 0

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.__bool__ and sys._getframe(1).f_code is tune_norm_params.__code__:
                self.reads += 1
            return func(*args, **(kwargs or {}))

    with CountTuningScalarReads() as scalar_reads:
        result = tune_norm_params(student, teacher, batches, names, config)

    assert result["skipped_steps"] == 0
    assert all(not torch.equal(param, before) for param, before in zip(params, original))

    before_skip = [param.detach().clone() for param in params]
    handle = params[-1].register_hook(lambda grad: torch.full_like(grad, float("inf")))
    try:
        result = tune_norm_params(student, teacher, batches, names, config)
    finally:
        handle.remove()
    assert result["skipped_steps"] == 1
    for param, expected in zip(params, before_skip):
        torch.testing.assert_close(param, expected, rtol=0, atol=0)
        assert param.grad is None

    assert scalar_reads.reads == 1
