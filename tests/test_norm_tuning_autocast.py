# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.quantization.config import NormConfig
from gptqmodel.quantization.norm_tuning import tune_norm_params
from tests.accelerator_gates import requires_nvidia_cuda


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")),
])
def test_native_norm_tuning_preserves_model_dtype_under_ambient_autocast(device):
    torch.manual_seed(932)
    config = LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False,
    )
    teacher = LlamaForCausalLM(config).to(device).eval()
    reference = copy.deepcopy(teacher)
    with torch.no_grad():
        reference.model.norm.weight[::2].mul_(1.57)
    student = copy.deepcopy(reference)
    data = [{"input_ids": torch.arange(8).reshape(2, 4)}]
    tuning = NormConfig(teacher=teacher, steps=3, reg=0, lr=0.1)
    expected = tune_norm_params(reference, teacher, data, ["model.norm"], tuning)

    with torch.autocast(device, dtype=torch.bfloat16):
        actual = tune_norm_params(student, teacher, data, ["model.norm"], tuning)
        assert torch.is_autocast_enabled(device)

    assert actual["history"] == expected["history"]
    torch.testing.assert_close(student.model.norm.weight, reference.model.norm.weight, rtol=0, atol=0)

