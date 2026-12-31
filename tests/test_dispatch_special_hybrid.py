# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify paged continuations against package model caches across page boundaries."""

import pytest
import torch
from module_tree.test_deepseek_v41_flash import model as v41_model  # noqa: F401
from module_tree.test_deepseek_v41_flash import v41_checkpoint  # noqa: F401
from test_hymba_local_port import tiny_model as hymba
from test_kimi_k3_local_port import KimiK3ForConditionalGeneration, KimiLinearForCausalLM, tiny_config, tiny_k3
from test_raon1_mini_local_port import _model as raon

from gptqmodel.models.dispatch import resolve_dispatch_model
from gptqmodel_torch import KVCacheConfig, RadixConfig
from gptqmodel_torch.dispatch import ContinuousDispatch, _BatchCache, _Page, _Request


@torch.inference_mode()
def compare_continuations(model):
    tokens = torch.tensor([[4, 7, 9, 13, 16, 5, 6, 8], [6, 5, 16, 13, 9, 7, 4, 3]])
    requests = [_Request(row.tolist(), 1, frozenset()) for row in tokens]
    native = None
    for start, stop in [(0, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8)]:
        for request in requests:
            request.position = start
            while 2 * len(request.pages) < stop:
                request.pages.append(_Page())
        pages = _BatchCache(requests, 2, 6)
        kwargs = {
            "input_ids": tokens[:, start:stop],
            "attention_mask": torch.ones_like(tokens[:, :stop]),
            "use_cache": True,
        }
        expected = model(cache=native, **kwargs)
        native = expected.cache
        actual = model(cache=pages, **kwargs)
        torch.testing.assert_close(actual.logits, expected.logits)
        assert actual.cache is pages

    widths = []

    def observe(**kwargs):
        widths.append(kwargs["input_ids"].size(1))
        return model(**kwargs)

    adapter = resolve_dispatch_model(model, forward=observe)
    scheduler = ContinuousDispatch(
        adapter,
        device="cpu",
        dtype=model.dtype,
        layer_count=6,
        kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()),
        model_masks=adapter.model_masks,
        full_prefill=adapter.full_prefill,
        replay_prefix=adapter.replay_prefix,
    )
    scheduler.submit("a", [4, 7, 9], max_new_tokens=4)
    scheduler.submit("b", [6, 5, 16], max_new_tokens=4)
    expected = model(input_ids=tokens[:, :3], use_cache=True)
    for step in range(4):
        events = scheduler.step()
        next_tokens = expected.logits[:, -1].argmax(dim=-1)
        assert events == [(name, token, step == 3) for name, token in zip(("a", "b"), next_tokens.tolist())]
        if step < 3:
            expected = model(input_ids=next_tokens[:, None], cache=expected.cache, use_cache=True)
    assert widths == [3, 1, 1, 1]


@pytest.mark.parametrize("family", ["raon", "hymba", "kimi_k3", "kimi_linear"])
def test_native_hybrid_dispatch(family):
    torch.manual_seed(91)
    model = {
        "raon": raon,
        "hymba": lambda: hymba(memory_tokens_interspersed_every=3),
        "kimi_linear": lambda: KimiLinearForCausalLM(tiny_config()).eval(),
        "kimi_k3": lambda: KimiK3ForConditionalGeneration(tiny_k3()).eval(),
    }[family]()
    compare_continuations(model)


def test_deepseek_v41_native_dispatch(v41_model):  # noqa: F811
    compare_continuations(v41_model.model)
