# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.definitions.bamba import BambaQModel
from gptqmodel.models.definitions.mamba_ssm import Mamba2QModel, MambaQModel


@pytest.mark.parametrize("model_type,definition", [("mamba", MambaQModel), ("mamba2", Mamba2QModel), ("bamba", BambaQModel)])
def test_selective_decoder_checkpoint_prefill_and_cached_decode(tmp_path, model_type, definition):
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    parameters = {"num_heads": 4, "n_groups": 2, "head_dim": 16, "chunk_size": 4} if model_type == "mamba2" else {}
    if model_type == "bamba":
        parameters.update(intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, attn_layer_indices=[1],
                          mamba_n_heads=4, mamba_d_head=16, mamba_d_state=4, mamba_chunk_size=4)
    config = AutoConfig.for_model(model_type, hidden_size=32, vocab_size=64, state_size=4,
                                  num_hidden_layers=2, **parameters)
    oracle = AutoModelForCausalLM.from_config(config).eval()
    oracle.save_pretrained(tmp_path)
    local = definition.loader.from_pretrained(tmp_path).eval()
    oracle_state = {canonicalize_checkpoint_key(name): value for name, value in oracle.state_dict().items()}
    assert set(local.state_dict()) == set(oracle_state)
    for name, value in local.state_dict().items():
        torch.testing.assert_close(value, oracle_state[name], msg=name)
    prompt = torch.tensor([[2, 5, 3, 7, 1], [0, 0, 5, 6, 1]])
    mask = prompt.ne(0).long()
    with torch.inference_mode():
        reference = oracle(prompt, attention_mask=mask, use_cache=True)
        actual = local(prompt, attention_mask=mask, use_cache=True)
        torch.testing.assert_close(actual.logits, reference.logits)
        step = torch.tensor([[2], [3]])
        torch.testing.assert_close(local(step, cache=actual.cache).logits, oracle(step, cache=reference.cache).logits)
