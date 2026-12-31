# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import KVCacheConfig, RadixConfig
from gptqmodel.models.base import BaseQModel
from gptqmodel_torch import BatchingConfig


def tiny_decoder(family):
    settings = {
        "vocab_size": 37,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "max_position_embeddings": 4,
    }
    if family == "internlm":
        from gptqmodel.models.ports.internlm.configuration_internlm import InternLMConfig
        from gptqmodel.models.ports.internlm.modeling_internlm import InternLMForCausalLM

        return InternLMForCausalLM(
            InternLMConfig(**settings, rotary={"type": "dynamic", "base": 10000, "scaling_factor": 2.0})
        )
    if family == "longllama":
        from gptqmodel.models.ports.llama.configuration_longllama import LongLlamaConfig
        from gptqmodel.models.ports.llama.modeling_longllama import LongLlamaForCausalLM

        return LongLlamaForCausalLM(
            LongLlamaConfig(**settings, last_context_length=2, mem_layers=[1], mem_dtype="bfloat16")
        )
    from gptqmodel.models.ports.decilm.configuration_decilm import DeciLMConfig
    from gptqmodel.models.ports.decilm.modeling_decilm import DeciLMForCausalLM

    return DeciLMForCausalLM(
        DeciLMConfig(
            **settings,
            block_configs=[
                {
                    "attention": {"n_heads_in_group": 2, "window_length": 4, "num_sink_tokens": 1},
                    "ffn": {"ffn_mult": 2.0},
                },
                {
                    "attention": {
                        "n_heads_in_group": 4,
                        "window_length": 3,
                        "num_sink_tokens": 1,
                        "unshifted_sink": True,
                    },
                    "ffn": {"ffn_mult": 2.0},
                },
            ],
        )
    )


@pytest.mark.parametrize("family", ["deci", "internlm", "longllama"])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
@torch.no_grad()
def test_native_prefill_then_cached_decode_keeps_request_state(family, device):
    torch.manual_seed(104)
    model = tiny_decoder(family).to(device).eval()
    prompts = [[3, 7, 13, 9, 15, 2, 4], [11, 14, 7, 6, 5, 8, 3]]
    calls = []
    native = {}

    def forward(input_ids, attention_mask, cache, use_cache):
        calls.append((len(cache.requests), input_ids.shape[1]))
        actual = model(input_ids=input_ids, attention_mask=attention_mask, cache=cache, use_cache=True)
        for row, request in enumerate(cache.requests):
            key = request.tokens[0]
            oracle = model(
                input_ids=input_ids[row : row + 1],
                attention_mask=attention_mask[row : row + 1],
                cache=native.get(key),
                use_cache=True,
            )
            native[key] = oracle.cache
            torch.testing.assert_close(actual.logits[row : row + 1], oracle.logits, atol=2e-6, rtol=1e-5)
            if family == "longllama":
                for stored, expected in zip(request.model_state["longllama"].layers, oracle.cache.layers):
                    torch.testing.assert_close(stored.positions, expected.positions)
                    if expected.memory is not None:
                        assert stored.memory.keys.dtype == torch.bfloat16
                        torch.testing.assert_close(stored.memory.masks, expected.memory.masks)
                        torch.testing.assert_close(stored.memory.keys, expected.memory.keys, atol=1e-3, rtol=1e-2)
                        torch.testing.assert_close(stored.memory.values, expected.memory.values, atol=1e-3, rtol=1e-2)
        return actual

    dispatch = BaseQModel.continuous_dispatch(
        SimpleNamespace(model=model, forward=forward), kv=KVCacheConfig(backend="paged", tokens_per_page=2, radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2)
    )
    assert dispatch.full_prefill and not dispatch.replay_prefix
    for i, prompt in enumerate(prompts):
        dispatch.submit(i, prompt, max_new_tokens=8)
    for _ in range(3):
        dispatch.step()
    assert dispatch.cancel(0)
    dispatch.submit(2, [16, 4, 8], max_new_tokens=3)
    while dispatch._active or dispatch._waiting:
        dispatch.step()
    assert calls[:3] == [(2, 7), (2, 1), (2, 1)]
    assert sum(size > 1 for _, size in calls) == 2
