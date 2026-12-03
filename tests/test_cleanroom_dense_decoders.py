# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from importlib import import_module

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM


@pytest.mark.parametrize("model_type", ["biogpt", "gpt_neox_japanese", "modernbert-decoder", "ctrl", "openai-gpt", "nanochat", "jais2", "persimmon"])
def test_checkpoint_prefill_cache_and_local_reload(model_type, tmp_path):
    torch.manual_seed(397)
    config = AutoConfig.for_model(
        model_type, vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        bos_token_id=0, pad_token_id=1, eos_token_id=2, attn_implementation="eager",
    )
    reference = AutoModelForCausalLM.from_config(config).eval()
    if model_type == "gpt_neox_japanese":
        with torch.no_grad():
            reference.gpt_neox_japanese.layers[-1].attention.dense_bias.normal_()
    reference.save_pretrained(tmp_path)
    port = import_module("gptqmodel.models.ports." + model_type.replace("-", "_"))
    local = getattr(port, type(reference).__name__).from_pretrained(tmp_path, attn_implementation="eager")
    assert local.state_dict().keys() == reference.state_dict().keys()
    ids = torch.tensor([[4, 5, 6, 3], [1, 1, 8, 9]])
    mask = ids.ne(1)
    with torch.inference_mode():
        target = reference(ids, attention_mask=mask)
        actual = local(ids, attention_mask=mask)
        torch.testing.assert_close(actual.logits[mask], target.logits[mask], atol=2e-6, rtol=1e-5)
        mask = torch.cat([mask, mask[:, -1:]], dim=-1)
        continuation = ids[:, -1:]
        if model_type == "openai-gpt":
            target = reference(torch.cat([ids, continuation], dim=1), attention_mask=mask)
        else:
            target = reference(continuation, attention_mask=mask, cache=target.cache)
        actual = local(continuation, attention_mask=mask, cache=actual.cache)
        torch.testing.assert_close(actual.logits, target.logits[:, -1:], atol=2e-6, rtol=1e-5)
