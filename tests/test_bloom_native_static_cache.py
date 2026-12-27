# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.bloom.configuration_bloom import BloomConfig
from gptqmodel.models.ports.native.bloom.modeling_bloom import BloomForCausalLM
from gptqmodel.models.ports.runtime import StaticCache


@pytest.mark.parametrize("left_padded", [False, True])
def test_native_bloom_supports_raw_and_prepared_static_masks(left_padded):
    torch.manual_seed(42)
    config = BloomConfig(vocab_size=37, hidden_size=32, n_layer=2, n_head=4,
                         bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model = BloomForCausalLM(config).eval()
    ids = torch.tensor([[0 if left_padded else 1, 3, 4, 5, 6, 7]])
    valid = ids.ne(0) if left_padded else None
    prefill_mask = valid[:, :-1] if valid is not None else None
    with torch.inference_mode():
        expected = model(ids[:, :-1], attention_mask=prefill_mask, use_cache=True)
        actual = model(ids[:, :-1], attention_mask=prefill_mask,
                       cache=StaticCache(config=config, max_cache_len=12), use_cache=True)
        first_real = 1 if left_padded else 0
        torch.testing.assert_close(actual.logits[:, first_real:], expected.logits[:, first_real:])
        actual_decode = model(ids[:, -1:], attention_mask=valid, cache=actual.cache, use_cache=True)
        expected_decode = model(ids[:, -1:], attention_mask=valid, cache=expected.cache, use_cache=True)
        torch.testing.assert_close(actual_decode.logits, expected_decode.logits)

    options = {"attention_mask": valid, "max_new_tokens": 2, "disable_compile": True,
               "return_dict_in_generate": True, "output_scores": True}
    generated = model.generate(ids, cache_implementation="static", **options)
    reference = model.generate(ids, **options)
    assert torch.equal(generated.sequences, reference.sequences)
    for score, oracle in zip(generated.scores, reference.scores, strict=True):
        torch.testing.assert_close(score, oracle)
