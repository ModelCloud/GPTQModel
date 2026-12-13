# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.mpt.configuration_mpt import MptConfig
from gptqmodel.models.ports.native.mpt.modeling_mpt import MptForCausalLM


def test_mpt_fractional_attention_dropout_survives_config_roundtrip(tmp_path):
    config = MptConfig(d_model=32, n_heads=4, n_layers=2, vocab_size=37, max_seq_len=64,
                       bos_token_id=1, eos_token_id=2, attn_config={"attn_pdrop": 0.2})
    config.save_pretrained(tmp_path)
    restored = MptConfig.from_pretrained(tmp_path)
    model = MptForCausalLM(restored)
    assert restored.attn_config.attn_pdrop == 0.2
    assert model.transformer.blocks[0].self_attn.attn_dropout_p == 0.2


@pytest.mark.parametrize("field", ["emb_pdrop", "resid_pdrop"])
def test_native_mpt_drops_expected_training_path(field):
    torch.manual_seed(42)
    options = {"d_model": 32, "n_heads": 4, "n_layers": 2, "vocab_size": 37, "max_seq_len": 64,
               "bos_token_id": 1, "eos_token_id": 2}
    reference = MptForCausalLM(MptConfig(**options))
    actual = MptForCausalLM(MptConfig(**options, **{field: 1.0}))
    actual.load_state_dict(reference.state_dict())
    ids = torch.tensor([[1, 3, 4, 5, 6]])
    with torch.inference_mode():
        expected = actual.lm_head(actual.transformer.final_layernorm(actual.transformer.token_embedding(ids)))
        if field == "emb_pdrop":
            expected = torch.zeros_like(expected)
        torch.testing.assert_close(actual.train()(ids, use_cache=False).logits, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual.eval()(ids, use_cache=False).logits,
                                   reference.eval()(ids, use_cache=False).logits, rtol=0, atol=0)
