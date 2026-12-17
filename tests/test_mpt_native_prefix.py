# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.mpt.configuration_mpt import MptConfig
from gptqmodel.models.ports.native.mpt.modeling_mpt import MptForCausalLM
from gptqmodel.models.ports.runtime import StaticCache


@pytest.mark.parametrize("static", [False, True])
def test_mpt_prefix_attention_matches_independent_mask(static):
    torch.manual_seed(42)
    opts = {
        "d_model": 32, "n_heads": 4, "n_layers": 2, "vocab_size": 37, "max_seq_len": 64,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0, "attn_implementation": "eager",
    }
    model = MptForCausalLM(MptConfig(**opts, attn_config={"prefix_lm": True})).eval()
    reference = MptForCausalLM(MptConfig(**opts)).eval()
    reference.load_state_dict(model.state_dict())
    tokens = torch.tensor([[0, 1, 3, 4, 5, 6, 7]])
    keep = tokens.ne(0)
    prefix = torch.tensor([[0, 1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    positions = torch.arange(tokens.shape[1])
    allowed = (positions[:, None] >= positions)[None] | (prefix[:, :, None] & prefix[:, None, :])
    allowed = allowed & keep[:, None, :]
    bias = torch.zeros_like(allowed, dtype=torch.float32).masked_fill(~allowed, torch.finfo(torch.float32).min)
    cache = StaticCache(config=model.config, max_cache_len=16) if static else None
    with torch.inference_mode():
        expected = reference(tokens, attention_mask=bias[:, None], use_cache=False, output_attentions=True)
        actual = model(tokens, prefix_mask=prefix, attention_mask=keep, use_cache=False, output_attentions=True)
        torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
        torch.testing.assert_close(actual.attentions[0], expected.attentions[0], atol=0, rtol=0)
        prefill = model(tokens[:, :-1], prefix_mask=prefix[:, :-1], attention_mask=keep[:, :-1], cache=cache, use_cache=True)
        cached = model(tokens[:, -1:], prefix_mask=prefix, attention_mask=keep, cache=prefill.cache, use_cache=True)
        torch.testing.assert_close(cached.logits, expected.logits[:, -1:], atol=1e-6, rtol=1e-6)

        generated = model.generate(
            tokens, prefix_mask=prefix, attention_mask=keep, max_new_tokens=2, use_cache=True,
            cache_implementation="static" if static else None, disable_compile=True,
            return_dict_in_generate=True, output_scores=True,
        )
        torch.testing.assert_close(generated.scores[0], expected.logits[:, -1], atol=1e-6, rtol=1e-6)
