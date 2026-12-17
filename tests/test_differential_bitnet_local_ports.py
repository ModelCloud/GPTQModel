# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from native_parity_naming import canonical_state_dict
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.definitions.differential import BitNetQModel, DiffLlamaQModel


@pytest.mark.parametrize("key,definition", [("diffllama", DiffLlamaQModel), ("bitnet", BitNetQModel)])
@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
def test_decoder_projected_logits_and_cached_continuation(tmp_path, key, definition, implementation):
    config = AutoConfig.for_model(key, vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                  num_attention_heads=4, num_key_value_heads=2, bos_token_id=1, eos_token_id=2)
    oracle = AutoModelForCausalLM.from_config(config, attn_implementation=implementation).eval()
    oracle.save_pretrained(tmp_path)
    local = definition.loader.from_pretrained(tmp_path, attn_implementation=implementation).eval()
    assert canonical_state_dict(local).keys() == canonical_state_dict(oracle).keys()
    prompt = torch.tensor([[1, 6, 4, 3, 2], [0, 0, 4, 7, 1]])
    mask = prompt.ne(0).long()
    with torch.inference_mode():
        a = oracle(prompt, attention_mask=mask, use_cache=True)
        b = local(prompt, attention_mask=mask, use_cache=True)
        torch.testing.assert_close(b.logits, a.logits)
        mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
        appended = torch.tensor([[5], [8]])
        torch.testing.assert_close(local(appended, attention_mask=mask, cache=b.cache).logits,
                                   oracle(appended, attention_mask=mask, cache=a.cache).logits)
