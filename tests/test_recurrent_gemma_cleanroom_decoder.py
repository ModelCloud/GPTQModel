# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.definitions.recurrent_gemma import RecurrentGemmaQModel


def test_recurrent_and_attention_checkpoint_continuation(tmp_path):
    config = AutoConfig.for_model("recurrent_gemma", hidden_size=32, vocab_size=64, intermediate_size=64,
                                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                  block_types=["recurrent", "attention"], attention_window_size=4)
    oracle = AutoModelForCausalLM.from_config(config).eval()
    oracle.save_pretrained(tmp_path)
    local = RecurrentGemmaQModel.loader.from_pretrained(tmp_path).eval()
    tokens = torch.tensor([[2, 5, 6, 4], [2, 7, 3, 9]])
    with torch.inference_mode():
        actual = local(tokens)
        torch.testing.assert_close(actual.logits, oracle(tokens, use_cache=False).logits)
        next_token = torch.tensor([[6], [8]])
        step = local(next_token, cache=actual.cache)
        full = oracle(torch.cat((tokens, next_token), dim=1), use_cache=False)
        torch.testing.assert_close(step.logits, full.logits[:, -1:], rtol=1e-5, atol=2e-6)
