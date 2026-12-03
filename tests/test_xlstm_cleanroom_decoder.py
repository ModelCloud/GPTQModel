# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.definitions.xlstm import xLSTMQModel


def test_xlstm_state_and_checkpoint_continuation(tmp_path):
    config = AutoConfig.for_model("xlstm", vocab_size=64, hidden_size=64, embedding_dim=64, num_heads=4,
                                  num_blocks=2, num_hidden_layers=2, qk_dim_factor=1.0, v_dim_factor=1.0)
    oracle = AutoModelForCausalLM.from_config(config).eval()
    oracle.save_pretrained(tmp_path)
    model = xLSTMQModel.loader.from_pretrained(tmp_path).eval()
    tokens = torch.tensor([[1, 4, 2, 6], [2, 5, 3, 1]])
    with torch.inference_mode():
        expected = oracle(tokens)
        actual = model(tokens)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=3e-6)
        for layer in actual.cache.rnn_state:
            for ours, theirs in zip(actual.cache.rnn_state[layer], expected.cache.rnn_state[layer], strict=True):
                torch.testing.assert_close(ours, theirs)
        token = torch.tensor([[8], [7]])
        torch.testing.assert_close(model(token, cache=actual.cache).logits,
                                   oracle(token, cache=expected.cache).logits, rtol=1e-5, atol=3e-6)
