# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.quantization.config import NormConfig
from gptqmodel.quantization.norm_tuning import tune_norm_params


def test_native_kl_reuses_the_difference_and_preserves_logit_gradients():
    torch.manual_seed(193)
    config = LlamaConfig(
        vocab_size=19, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=False,
    )
    teacher = LlamaForCausalLM(config).eval()
    student = copy.deepcopy(teacher)
    with torch.no_grad():
        student.model.norm.weight[::2].mul_(1.2)
    tokens = torch.arange(5).reshape(1, 5)
    observed = {}

    def capture_logits(_module, _args, output):
        observed["logits"] = output.detach().clone()
        output.register_hook(lambda grad: observed.setdefault("grad", grad.detach().clone()))

    with torch.no_grad():
        target = teacher(tokens, use_cache=False).logits.float().log_softmax(-1)
    handle = student.lm_head.register_forward_hook(capture_logits)
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
            result = tune_norm_params(
                student, teacher, [{"input_ids": tokens}], ["model.norm"],
                NormConfig(teacher=teacher, steps=1, reg=0),
            )
    finally:
        handle.remove()

    logits = observed["logits"]
    student_distribution = logits.float().log_softmax(-1)
    reference = (target.exp() * (target - student_distribution)).sum(-1).mean()
    gradient = (logits.double().softmax(-1) - target.double().softmax(-1)) / logits.shape[1]
    assert result["history"][0]["kl"] == pytest.approx(reference.item(), abs=1e-8)
    torch.testing.assert_close(observed["grad"], gradient.float(), rtol=2e-6, atol=5e-8)
    products = [
        event.name for event in profile.events()
        if event.name in ("aten::mul", "aten::mul_") and event.input_shapes[:2] == [[1, 5, 19], [1, 5, 19]]
    ]
    assert products[0] == "aten::mul_"

