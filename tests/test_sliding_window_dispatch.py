# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from gptqmodel_torch.dispatch import ContinuousDispatch


@pytest.mark.parametrize("window,capacity,full_prefill", [(1, 0, False), (1, 16, False), (2, 1, False),
                                                           (3, 16, False), (8, 4, False), (4, 0, True)])
def test_windowed_kv_lifetime_and_prefix_reuse(window, capacity, full_prefill):
    page_size = 3
    visited = []

    def forward(input_ids, cache, attention_mask, position_ids, **kwargs):
        visited.append(position_ids[:, 0].tolist())
        values = input_ids[:, None, :, None].float()
        _, history = cache.update(values, values, 0)
        assert history.size(2) <= window - 1 + input_ids.size(1)
        previous = cache.layers[0].keys
        for i, req in enumerate(cache.requests):
            start = max(0, req.position + 1 - window)
            assert cache.key_offsets[i] == start
            count = req.position - start
            assert previous[i, 0, :count, 0].tolist() == req.tokens[start:req.position]
            for j, pos in enumerate(position_ids[i].tolist()):
                allowed = attention_mask[i, 0, j] == 0
                visible = history[i, 0, allowed, 0].tolist()
                assert visible == req.tokens[max(0, pos + 1 - window):pos + 1]
        scores = (history[:, 0, :, 0][:, None, :] * (attention_mask[:, 0] == 0)).sum(-1)
        return SimpleNamespace(logits=torch.nn.functional.one_hot(scores.long() % 17, 17))

    engine = ContinuousDispatch(forward, kv=KVCacheConfig(backend="paged", tokens_per_page=page_size, attn="gather", radix=RadixConfig(max_pages=capacity)),  sliding_window=window,
                                full_prefill=full_prefill, dtype=torch.float32, device="cpu", layer_count=1)
    prompt = [i % 17 for i in range(31)]
    engine.submit("long", prompt, max_new_tokens=70)

    def step():
        events = engine.step()
        for req in engine._active.values():
            limit = (window + 2 * page_size - 3) // page_size
            assert len(req.pages) <= max(2 if capacity else 1, limit)
        assert len(engine._prefix) <= capacity
        return events

    while not step():
        pass
    engine.submit("late", prompt, max_new_tokens=2)
    step()
    if capacity >= 16 and not full_prefill:
        assert visited[-1][1] == 30
    assert engine.cancel("late")
    events = []
    while engine._active:
        events.extend(step())
    assert len(events) == 68
    assert events[-1][2]
