# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Paged batch-cache KV gather parity and launch-count regressions."""

import pytest
import torch

from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request


def _reference_gather(cache, key, value, layer_idx, *, write):
    """The original per-page gather used as the numerical oracle."""
    query_length = key.shape[-2]
    lengths = [req.position + query_length for req in cache.requests]
    offsets = cache.key_offsets_for_layer(layer_idx)

    def gather(tensor, slot):
        batch, heads, _, width = tensor.shape
        visible = max(end - start for end, start in zip(lengths, offsets))
        output = tensor.new_zeros(batch, heads, visible, width)
        for row, req in enumerate(cache.requests):
            name = (layer_idx, slot)
            first_key = offsets[row]
            end = lengths[row] if write else req.position
            for page_index, stored in cache._layer_pages(
                req, layer_idx, allocate_through=end if write else None
            ):
                start = page_index * cache.page_size
                stop = min(end, start + cache.page_size)
                if stop > req.position:
                    begin = max(start, req.position)
                    if name not in stored.layers:
                        stored.layers[name] = tensor.new_empty(heads, cache.page_size, width)
                    stored.layers[name][:, begin - start : stop - start].copy_(
                        tensor[row, :, begin - req.position : stop - req.position]
                    )
                lo = max(first_key, start)
                if lo < stop:
                    output[row, :, lo - first_key : stop - first_key].copy_(
                        stored.layers[name][:, lo - start : stop - start]
                    )
            if not write:
                begin = req.position - first_key
                output[row, :, begin : begin + query_length].copy_(tensor[row])
        return output

    return gather(key, 0), gather(value, 1)


def _build_cache(positions, page_size, layout, dtype, device, *, layers=2):
    sliding_window = 9 if layout == "sliding" else None
    layer_windows = (None, 7) if layout == "layer_window" else None
    requests = [_Request([], 1, frozenset(), pages=[], position=0) for _ in positions]
    cache = _BatchCache(
        requests, page_size, layer_count=layers,
        sliding_window=sliding_window, layer_windows=layer_windows,
    )
    torch.manual_seed(1234)
    for req, target in zip(requests, positions):
        while req.position < target:
            step = min(5, target - req.position)
            total = req.position + step
            need = (total + page_size - 1) // page_size - len(req.pages)
            req.pages.extend(_Page() for _ in range(need))
            for layer in range(layers):
                key = torch.randn(1, 4, step, 8, dtype=dtype, device=device)
                value = torch.randn(1, 4, step, 8, dtype=dtype, device=device)
                single = _BatchCache(
                    [req], page_size, layer_count=layers,
                    sliding_window=sliding_window, layer_windows=layer_windows,
                )
                _reference_gather(single, key, value, layer, write=True)
            req.position += step
    return cache


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
@pytest.mark.parametrize("page_size", [1, 3, 16])
@pytest.mark.parametrize("layout", ["full", "sliding", "layer_window"])
@pytest.mark.parametrize("write", [True, False])
@pytest.mark.parametrize("query_length", [1, 5])
def test_paged_gather_matches_per_page_reference(device, page_size, layout, write, query_length):
    dtype = torch.float32
    positions = [0, 37, 64]
    expected_cache = _build_cache(positions, page_size, layout, dtype, device)
    actual_cache = _build_cache(positions, page_size, layout, dtype, device)
    torch.manual_seed(99)
    key = torch.randn(len(positions), 4, query_length, 8, dtype=dtype, device=device)
    value = torch.randn(len(positions), 4, query_length, 8, dtype=dtype, device=device)
    layer_idx = 1 if layout == "layer_window" else 0

    expected_key, expected_value = _reference_gather(expected_cache, key, value, layer_idx, write=write)
    if write:
        actual_key, actual_value = actual_cache.update(key, value, layer_idx)
    else:
        actual_key, actual_value = actual_cache.preview(key, value, layer_idx)
    assert torch.equal(actual_key, expected_key)
    assert torch.equal(actual_value, expected_value)

    # A follow-up read must observe identical stored pages after an update.
    follow_key = torch.randn(len(positions), 4, 1, 8, dtype=dtype, device=device)
    follow_value = torch.randn(len(positions), 4, 1, 8, dtype=dtype, device=device)
    expected_key, expected_value = _reference_gather(
        expected_cache, follow_key, follow_value, layer_idx, write=False
    )
    actual_key, actual_value = actual_cache.preview(follow_key, follow_value, layer_idx)
    assert torch.equal(actual_key, expected_key)
    assert torch.equal(actual_value, expected_value)


def test_preview_gathers_pages_without_per_page_copies(monkeypatch):
    page_size = 4
    sequence = 256
    pages = sequence // page_size
    cache = _BatchCache(
        [_Request([], 1, frozenset(), pages=[_Page() for _ in range(pages)], position=0)],
        page_size, layer_count=1,
    )
    torch.manual_seed(5)
    key = torch.randn(1, 4, sequence, 8)
    value = torch.randn(1, 4, sequence, 8)
    cache.update(key, value, 0)
    cache.requests[0].position = sequence
    next_key = torch.randn(1, 4, 1, 8)
    next_value = torch.randn(1, 4, 1, 8)

    copies = []
    original_copy = torch.Tensor.copy_

    def counting_copy(tensor, other, *args, **kwargs):
        copies.append(tensor.shape)
        return original_copy(tensor, other, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", counting_copy)
    gathered = cache.preview(next_key, next_value, 0)
    assert gathered[0].shape == (1, 4, sequence + 1, 8)
    assert len(copies) <= 8, f"preview issued {len(copies)} copies for {pages} pages"

    copies.clear()
    cache.requests[0].pages.append(_Page())
    gathered = cache.update(next_key, next_value, 0)
    assert gathered[0].shape == (1, 4, sequence + 1, 8)
    assert len(copies) <= 8, f"update issued {len(copies)} copies for {pages} pages"
