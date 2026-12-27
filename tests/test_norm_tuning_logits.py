# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.quantization.config import NormConfig
from gptqmodel.quantization.norm_tuning import tune_norm_params


def _llama(vocab_size):
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=vocab_size, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        bos_token_id=0, eos_token_id=0, tie_word_embeddings=False,
    )).eval()


@pytest.mark.parametrize("teacher_vocab", [1, 2, 8])
def test_norm_tuning_checks_logit_vocabulary_before_updating(teacher_vocab):
    torch.manual_seed(193)
    student, teacher = _llama(8), _llama(teacher_vocab)
    tokens = torch.zeros((1, 4), dtype=torch.long)
    batches = [{"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}]
    before = student.model.norm.weight.detach().clone()
    config = NormConfig(teacher=teacher, steps=1, reg=0)
    if teacher_vocab == 8:
        result = tune_norm_params(student, teacher, batches, ["model.norm"], config)
        assert result["skipped_steps"] == 0
        assert not torch.equal(student.model.norm.weight, before)
    else:
        with pytest.raises(ValueError, match="teacher and student logits must have the same shape"):
            tune_norm_params(student, teacher, batches, ["model.norm"], config)
        torch.testing.assert_close(student.model.norm.weight, before, rtol=0, atol=0)
