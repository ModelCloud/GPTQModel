# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.definitions.rwkv import RwkvQModel


def test_rwkv_checkpoint_and_batched_state_match_full_context(tmp_path):
    config = AutoConfig.for_model("rwkv", vocab_size=64, hidden_size=32, num_hidden_layers=4, rescale_every=2)
    ref = AutoModelForCausalLM.from_config(config).eval()
    ref.save_pretrained(tmp_path)
    local = RwkvQModel.loader.from_pretrained(tmp_path).eval()
    ids = torch.tensor([[1, 4, 7, 9], [1, 12, 3, 5]])
    with torch.inference_mode():
        expected = ref(ids, output_hidden_states=True)
        actual = local(ids, output_hidden_states=True)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=2e-5, atol=4e-6)
        for x, y in zip(actual.state, expected.state, strict=True):
            torch.testing.assert_close(x, y, rtol=2e-5, atol=4e-6)
        for x, y in zip(actual.hidden_states, expected.hidden_states, strict=True):
            torch.testing.assert_close(x, y, rtol=2e-5, atol=4e-6)
        token = torch.tensor([[3], [2]])
        step = local(token, state=actual.state)
        full = ref(torch.cat((ids, token), dim=1))
        torch.testing.assert_close(step.logits, full.logits[:, -1:], rtol=2e-5, atol=4e-6)
