# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from gptqmodel_torch.dispatch import ContinuousDispatch


@pytest.mark.parametrize("capacity,full_prefill", [(0, False), (2, False), (12, False), (4, True)])
def test_mixed_window_pages_preserve_shared_prefixes(capacity, full_prefill):
    windows = (None, 1, 5)
    seen = []

    def forward(input_ids, position_ids, attention_mask, cache, **kwargs):
        seen.append(position_ids[:, 0].tolist())
        for layer, window in enumerate(windows):
            values = (input_ids + 10 * layer)[:, None, :, None].float()
            keys, _ = cache.update(values, values, layer)
            offsets = cache.key_offsets_for_layer(layer)
            for row, req in enumerate(cache.requests):
                end = req.position + input_ids.size(1)
                start = max(0, req.position + 1 - window) if window else 0
                assert offsets[row] == start
                assert keys[row, 0, :end-start, 0].tolist() == [i + 10 * layer for i in req.tokens[start:end]]
                assert cache.layers[layer].keys[row, 0, :req.position-start, 0].tolist() == [
                    i + 10 * layer for i in req.tokens[start:req.position]
                ]
            assert keys.size(2) == max(r.position + input_ids.size(1) - k for r, k in zip(cache.requests, offsets))
        assert attention_mask.size(-1) == max(r.position for r in cache.requests) + input_ids.size(1)
        return SimpleNamespace(logits=torch.nn.functional.one_hot((input_ids + 1) % 11, 11))

    disp = ContinuousDispatch(forward, device="cpu", dtype=torch.float32, layer_count=3, layer_windows=windows,
                              kv=KVCacheConfig(backend="paged", tokens_per_page=3, attn="gather", radix=RadixConfig(max_pages=capacity)),  full_prefill=full_prefill)

    def step():
        events = disp.step()
        for req in disp._active.values():
            for layer, pages in req.window_pages.items():
                first = max(0, req.position + 1 - windows[layer]) // 3
                assert list(pages) == list(range(first, (req.position + 2) // 3))
            for page in req.pages:
                assert set(page.layers) <= {(0, 0), (0, 1)}
                if not page.indexed:
                    assert not getattr(page, "window_payloads", None)
        assert len(disp._prefix) <= capacity
        return events

    prompt = [i % 11 for i in range(29)]
    disp.submit("first", prompt, max_new_tokens=48)
    while not step():
        pass
    disp.submit("reused", prompt[:10] + [7, 3], max_new_tokens=3)
    disp.submit("other", [9, 9, 9, 9], max_new_tokens=4)
    step()
    if capacity == 12:
        assert seen[-1][1] == 9
    while "reused" in disp._active:
        step()
    cancelled = disp.cancel("first")
    assert cancelled
    while disp._active:
        step()


def test_prefix_eviction_keeps_live_sliding_kv_until_its_window_expires():
    def forward(input_ids, cache, **kwargs):
        for layer in range(2):
            values = input_ids[:, None, :, None].float()
            keys, _ = cache.update(values, values, layer)
            for i, (req, start) in enumerate(zip(cache.requests, cache.key_offsets_for_layer(layer))):
                expected = req.tokens[start:req.position + 1]
                assert keys[i, 0, :len(expected), 0].tolist() == expected
        return SimpleNamespace(logits=torch.nn.functional.one_hot(input_ids, 10))

    disp = ContinuousDispatch(forward, device="cpu", dtype=torch.float32, layer_count=2, layer_windows=(None, 7),
                              kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=1)))
    disp.submit("a", [1, 2, 3], max_new_tokens=12)
    disp.step()
    disp.step()
    owner = disp._active["a"]
    page = owner.pages[0]
    payload = owner.window_pages[1][0]
    disp.submit("b", [1, 2, 4], max_new_tokens=9)
    disp.step()
    assert disp._active["b"].window_pages[1][0] is payload
    disp.submit("evict", [7, 6, 5], max_new_tokens=1)
    disp.step()
    disp.step()
    assert not page.indexed and not page.window_payloads
    assert owner.window_pages[1][0] is payload
    cancelled = disp.cancel("b")
    assert cancelled
    while disp._active:
        disp.step()
    assert 0 not in owner.window_pages[1]
