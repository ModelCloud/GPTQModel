# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from gptqmodel.models.ports.native.gpt_bigcode.configuration_gpt_bigcode import GPTBigCodeConfig
from gptqmodel.models.ports.native.gpt_bigcode.modeling_gpt_bigcode import GPTBigCodeForCausalLM


def test_gpt_bigcode_automatic_cross_attention_cache():
    config = GPTBigCodeConfig(
        vocab_size=37, n_positions=32, n_embd=32, n_head=4, n_layer=2,
        bos_token_id=1, eos_token_id=2, add_cross_attention=True, multi_query=False,
        attn_implementation="eager",
    )
    model = GPTBigCodeForCausalLM(config).eval()
    ids = torch.tensor([[1, 3, 4, 5, 6, 7]])
    encoder = torch.randn(1, 41, config.n_embd)
    calls = []

    with torch.inference_mode():
        # The caller can still request a self-only cache; the uncached cross projections
        # provide an independent reference with the exact same weights and input.
        reference = model(ids[:, :3], encoder_hidden_states=encoder, cache=DynamicCache(config=config), use_cache=True)
        handle = model.transformer.h[0].crossattention.fused_qkv.register_forward_hook(
            lambda *_: calls.append(1)
        )
        actual = model(ids[:, :3], encoder_hidden_states=encoder, use_cache=True)
        handle.remove()
        torch.testing.assert_close(actual.logits, reference.logits, rtol=0, atol=0)
        for token_ids in ids[:, 3:].split(1, dim=1):
            reference = model(token_ids, encoder_hidden_states=encoder, cache=reference.cache, use_cache=True)
            handle = model.transformer.h[0].crossattention.fused_qkv.register_forward_hook(
                lambda *_: calls.append(1)
            )
            actual = model(token_ids, encoder_hidden_states=encoder, cache=actual.cache, use_cache=True)
            handle.remove()
            torch.testing.assert_close(actual.logits, reference.logits, rtol=0, atol=0)

    assert calls == [1]
    assert isinstance(actual.cache, EncoderDecoderCache)
    assert actual.cache.cross_attention_cache.get_seq_length() == encoder.shape[1]
