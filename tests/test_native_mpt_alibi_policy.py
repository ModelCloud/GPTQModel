# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from transformers.masking_utils import create_causal_mask

from gptqmodel.models.ports.native.mpt.configuration_mpt import MptConfig
from gptqmodel.models.ports.native.mpt.modeling_mpt import MptForCausalLM


def test_native_mpt_disables_alibi_and_preserves_causal_cache():
    torch.manual_seed(42)
    config = MptConfig(d_model=32, n_heads=4, n_layers=2, vocab_size=37, max_seq_len=64,
                       bos_token_id=1, eos_token_id=2, learned_pos_emb=False,
                       attn_config={"alibi": False}, attn_implementation="eager")
    model = MptForCausalLM(config).eval()
    ids = torch.tensor([[1, 3, 4, 5, 6, 7]])
    with torch.inference_mode():
        reference = model.transformer.token_embedding(ids)
        mask = create_causal_mask(config, reference, None, None, torch.arange(ids.shape[1]).unsqueeze(0))
        for block in model.transformer.blocks:
            reference = block(reference, position_bias=torch.zeros(4, 1, ids.shape[1]), attention_mask=mask)
        expected = model.lm_head(model.transformer.final_layernorm(reference))
        actual = model(ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        prefix = model(ids[:, :-1], use_cache=True)
        cached = model(ids[:, -1:], cache=prefix.cache, use_cache=True).logits
        torch.testing.assert_close(cached, expected[:, -1:], atol=1e-6, rtol=1e-6)


def test_mpt_learned_positions_restore_when_alibi_is_disabled(tmp_path):
    from gptqmodel.models.definitions.mpt import MptQModel

    config = MptConfig(d_model=32, n_heads=4, n_layers=1, vocab_size=37, max_seq_len=64,
                       bos_token_id=1, eos_token_id=2, learned_pos_emb=True,
                       attn_config={"alibi": False}, attn_implementation="eager")
    model = MptForCausalLM(config).eval()
    ids = torch.tensor([[1, 3, 4, 5, 6]])
    positions = torch.tensor([[5, 6, 7, 8, 9]])
    model.save_pretrained(tmp_path)
    restored = MptQModel.loader.from_pretrained(tmp_path, attn_implementation="eager").eval()
    with torch.inference_mode():
        hidden = restored.transformer.token_embedding(ids) + model.transformer.wpe(positions)
        mask = create_causal_mask(config, hidden, None, None, positions)
        hidden = restored.transformer.blocks[0](hidden, position_bias=None, attention_mask=mask)
        expected = restored.lm_head(restored.transformer.final_layernorm(hidden))
        actual = restored(ids, position_ids=positions, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
