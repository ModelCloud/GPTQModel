# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy
import random

import torch

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.quantization.config import NormConfig
from gptqmodel.quantization.norm_tuning import tune_norm_params


def test_norm_tuning_snapshots_only_the_seeded_schedule():
    torch.manual_seed(193)
    config = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=False,
    )
    teacher = LlamaForCausalLM(config).eval()
    student = copy.deepcopy(teacher)
    with torch.no_grad():
        student.model.norm.weight[::2].mul_(1.2)
    with torch.inference_mode():
        batches = [{"input_ids": torch.full((1, 7), token, dtype=torch.long),
                    "attention_mask": torch.ones((1, 7), dtype=torch.long)}
                   for token in range(16)]
    seed = 2
    rng = random.Random(seed)
    expected = [rng.randrange(len(batches)) for _ in range(5)]
    assert 1 < len(set(expected)) < len(expected)
    observed = []
    handle = student.register_forward_pre_hook(
        lambda _module, _args, kwargs: observed.append(kwargs["input_ids"][0, 0].item()),
        with_kwargs=True,
    )
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
            result = tune_norm_params(
                student, teacher, batches, ["model.norm"], NormConfig(teacher=teacher, steps=5, seed=seed),
            )
    finally:
        handle.remove()

    assert observed == expected
    assert result["skipped_steps"] == 0
    assert student.model.norm.weight[0] != 1.2
    assert all(batch["input_ids"].is_inference() for batch in batches)
    clones = [
        event for event in profile.events()
        if event.name == "aten::clone" and event.input_shapes[0] == [1, 7]
    ]
    assert len(clones) == 2 * len(set(expected))

