# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from transformers.cache_utils import DynamicCompressedLayer

from gptqmodel_torch.compressed_cache import _CompressedPage, update_dense_compressed_states
from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request


def request(pages=None, *, source=None):
    row = _Request([], 1, frozenset(), pages=[_Page()] if pages is None else list(pages))
    if source is not None:
        row.sequence_state.update(source.sequence_state)
    return row


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_dense_compression_replaces_ragged_groups_and_handles_empty_updates(device):
    counts = torch.tensor([[0, 1, 2, 3, 4, 5, 6], [0, 0, 0, 1, 2, 3, 4]], device=device)
    previous = torch.tensor([[[10.0]], [[11.0]]], device=device)
    states = torch.tensor([[[20.0], [21.0]], [[30.0], [31.0]]], device=device)
    history = update_dense_compressed_states(previous, states, counts, 2, 3)
    torch.testing.assert_close(history, states.new_tensor([[[10.0], [20.0]], [[30.0], [31.0]]]))
    empty = update_dense_compressed_states(history, states[:, :0], counts, 2, 3)
    torch.testing.assert_close(empty, history)
    torch.testing.assert_close(previous, states.new_tensor([[[10.0]], [[11.0]]]))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
@pytest.mark.parametrize("group_size", [1, 3, 8])
def test_grouped_streams_across_pages_and_shared_prefix(group_size, device):
    page_size = 2
    root = request()
    # Use independent cache objects to retain the exact per-branch reference
    # throughout mixed batches that cross incomplete-group and page boundaries.
    refs = [DynamicCompressedLayer(), DynamicCompressedLayer()]
    for pos in range(1, 13):
        if pos == 5:
            branches = [request(root.pages, source=root), request(root.pages, source=root)]
        rows = [root] if pos <= 4 else branches
        if pos > 1 and (pos - 1) % page_size == 0:
            for row in rows:
                row.pages.append(_Page())
        cache = _BatchCache(rows, page_size)
        candidates = torch.tensor([[[pos + branch * 100.0]] for branch in range(len(rows))], device=device)
        tails = candidates.expand(-1, group_size, -1).clone()
        counts = torch.arange(pos + 1, device=device).expand(len(rows), -1)
        previous = cache.get_compression_tail(4)
        if pos > 1:
            expected = torch.cat([ref.compression_tails["indexer"] for ref in refs[: len(rows)]])
            torch.testing.assert_close(previous, expected)
        got = cache.update_compressed_states(candidates, 4, counts, 1, group_size, tail=tails)
        other = cache.update_compressed_states(candidates + 30, 4, counts, 1, group_size, name="kv")
        torch.testing.assert_close(other, got + 30)
        assert cache.get_compression_tail(4, "kv") is None
        for idx, ref in enumerate(refs):
            row = min(idx, len(rows) - 1)
            want = ref.update_compressed_states(
                candidates[row : row + 1].clone(), counts[row : row + 1], 1, group_size, tail=tails[row : row + 1]
            )
            torch.testing.assert_close(got[row : row + 1], want)
        if pos >= 5:
            torch.testing.assert_close(
                _BatchCache([root], page_size).get_compression_tail(4),
                torch.full((1, group_size, 1), 4.0, device=device),
            )


def test_padding_overwrites_partial_groups_by_token_count():
    rows = [request(), request()]
    cache = _BatchCache(rows, 4)
    ref = DynamicCompressedLayer()
    # First row has three valid tokens. The second has just one. The new
    # candidates therefore replace different groups on the next call.
    masks = torch.tensor([[0, 0, 1, 2, 3], [0, 0, 0, 0, 1]])
    states = torch.tensor([[[10.0], [20.0]], [[30.0], [0.0]]])
    for qlen in [4, 1, 1]:
        if qlen == 1:
            masks = torch.cat((masks, masks[:, -1:] + 1), 1)
            states = torch.tensor([[[100.0]], [[200.0]]]) + masks.size(1)
            if masks.size(1) == 6:
                for row in rows:
                    row.pages.append(_Page())
        got = cache.update_compressed_states(states, 0, masks, qlen, group_size=2)
        want = ref.update_compressed_states(states, masks, qlen, group_size=2)
        torch.testing.assert_close(got, want)


def test_linear_and_optional_tails_mix_new_rows_and_private_branches():
    shared = request()
    seed = _BatchCache([shared], 2)
    memory = torch.arange(8.0).reshape(1, 2, 2, 2)
    seed.set_linear_cache(1, memory)
    seed.update_compressed_states(torch.ones(1, 1, 1), 1, torch.tensor([[0, 1]]), 1, tail=memory)
    memory.zero_()
    fork = request(shared.pages + [_Page()], source=shared)
    fresh = request()
    cache = _BatchCache([fresh, fork], 2)
    expected = torch.stack([torch.zeros(2, 2, 2), torch.arange(8.0).reshape(2, 2, 2)])
    torch.testing.assert_close(cache.get_linear_cache(1), expected)
    torch.testing.assert_close(cache.get_compression_tail(1), expected)
    assert cache.get_linear_cache(0) is None
    cache.set_linear_cache(1, expected + 7)
    fork.pages.extend([_Page(), _Page()])
    torch.testing.assert_close(cache.get_compression_tail(1), expected)
    torch.testing.assert_close(seed.get_linear_cache(1), expected[1:])


@pytest.mark.parametrize(("family", "prefill_length"), [("deepseek_v4", 127), ("dots3_note", 11), ("minimax", 11)])
@torch.no_grad()
def test_multitoken_prefill_and_decode_past_page_and_window_boundaries(family, prefill_length):
    from gptqmodel.models.ports.native.auto import (
        CONFIG_MAPPING,
        NativeForCausalLM,
        NativeForImageTextToText,
    )

    fixtures = Path(__file__).parent / "fixtures" / "ports" / "native_parity"
    settings = json.loads((fixtures / f"{family}.json").read_text())["config"]
    model_class = NativeForCausalLM
    if family == "deepseek_v4":
        settings["max_position_embeddings"] = 160
        settings["sliding_window"] = 5
    elif family == "dots3_note":
        settings["text_config"]["sliding_window"] = 5
        model_class = NativeForImageTextToText
    config = CONFIG_MAPPING[family](**settings)
    torch.manual_seed(731)
    model = model_class.from_config(config, attn_implementation="eager").eval()
    page_size = 3
    row = request([])
    native_cache = None
    for length in [prefill_length] + [1] * 12:
        end = row.position + length
        row.pages.extend(_Page() for _ in range((end + page_size - 1) // page_size - len(row.pages)))
        tokens = torch.randint(12, 40, (1, length))
        kwargs = {"input_ids": tokens, "attention_mask": torch.ones(1, end, dtype=torch.long), "use_cache": True}
        if row.position == 0 and family == "dots3_note":
            tokens[:, 2:4] = config.audio_token_id
            kwargs.update(input_features=torch.randn(1, 8, 16), chunk_sample_lengths=torch.tensor([64]))
        expected = model(**kwargs, cache=native_cache)
        actual = model(**kwargs, cache=_BatchCache([row], page_size))
        torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)
        native_cache = expected.cache
        row.position = end


def _reference_update_compressed_states(
    cache, states, layer_idx, attention_mask, query_length, group_size=1, name="indexer", tail=None, groups=None
):
    """The original per-page merge retained as an exact oracle."""
    stream = ("compressed", layer_idx, name)
    past_groups = attention_mask[:, -query_length - 1].long() // group_size
    candidates = states.size(1)
    page_span = (cache.page_size + group_size - 1) // group_size
    capacity = (attention_mask.size(1) - 1 + group_size - 1) // group_size
    initialized = any(stream in page.layers for req in cache.requests for page in req.pages)
    capacity = max(capacity, candidates) if initialized else candidates
    write_offsets = torch.arange(candidates, device=states.device)
    histories = []
    max_width = 0
    for req, first, values in zip(cache.requests, past_groups, states):
        page = req.pages[-1]
        record = page.layers.get(stream)
        width = page_span + candidates
        if record is None:
            record = _CompressedPage(first.clone(), first.clone(), values.new_zeros((width, *values.shape[1:])))
            page.layers[stream] = record
        elif width > record.values.size(0):
            missing = width - record.values.size(0)
            record.values = torch.cat((record.values, values.new_zeros((missing, *values.shape[1:]))))
        if candidates:
            record.values.index_copy_(0, first - record.first_group + write_offsets, values)
            record.end_group = torch.maximum(record.end_group, first + candidates)
        history = [p.layers[stream] for p in req.pages if stream in p.layers]
        histories.append(history)
        max_width = max(max_width, *(entry.values.size(0) for entry in history))

    if tail is not None:
        cache._write_state(("compression_tail", layer_idx, name), tail)

    merged = states.new_zeros((len(histories), capacity + max_width, *states.shape[2:]))
    offsets = torch.arange(max_width, device=states.device)
    for row, history in zip(merged, histories):
        for entry in history:
            local = offsets[: entry.values.size(0)]
            indices = entry.first_group + local
            live = (indices < entry.end_group) & (indices < capacity)
            row.index_copy_(0, torch.where(live, indices, capacity + local), entry.values)
    return merged[:, :capacity].contiguous()


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
@pytest.mark.parametrize(("page_size", "group_size"), [(2, 1), (2, 3), (3, 2), (4, 4), (16, 4)])
def test_compressed_state_merge_matches_pagewise_reference(device, page_size, group_size):
    rows = 2
    torch.manual_seed(77)
    expected_rows = [_Request([], 1, frozenset(), pages=[_Page()], position=0) for _ in range(rows)]
    actual_rows = [_Request([], 1, frozenset(), pages=[_Page()], position=0) for _ in range(rows)]
    expected = _BatchCache(expected_rows, page_size, layer_count=1)
    actual = _BatchCache(actual_rows, page_size, layer_count=1)
    dim = 6
    for step in range(1, 18):
        for requests in (expected_rows, actual_rows):
            for req in requests:
                need = (step + page_size - 1) // page_size - len(req.pages)
                req.pages.extend(_Page() for _ in range(need))
        candidates = 3 if step == 1 else (0 if step % 7 == 0 else 1)
        counts = torch.arange(step + 1, device=device).expand(rows, -1).clone()
        counts[1:] = counts[1:].clamp(max=max(0, step - 1))
        states = torch.randn(rows, candidates, dim, device=device)
        tail = torch.randn(rows, group_size, dim, device=device) if step % 2 else None
        want = _reference_update_compressed_states(
            expected, states, 0, counts, 1, group_size, tail=tail
        )
        got = actual.update_compressed_states(states, 0, counts, 1, group_size, tail=tail)
        assert torch.equal(got, want), f"step {step} output mismatch"
        assert torch.equal(actual.get_compression_tail(0), expected.get_compression_tail(0))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_compressed_state_merge_uses_single_scatter_per_row(monkeypatch, device):
    page_size = 4
    group_size = 1
    page_count = 64
    sequence = page_size * page_count
    dim = 8
    req = _Request([], 1, frozenset(), pages=[_Page() for _ in range(page_count)], position=sequence)
    stream = ("compressed", 0, "indexer")
    torch.manual_seed(3)
    for page_index, page in enumerate(req.pages):
        first = torch.tensor(page_index * page_size, device=device)
        page.layers[stream] = _CompressedPage(
            first, first + page_size, torch.randn(page_size, dim, device=device)
        )
    cache = _BatchCache([req], page_size, layer_count=1)
    counts = torch.arange(sequence + 1, device=device).expand(1, -1)
    states = torch.randn(1, 1, dim, device=device)

    calls = []
    original = torch.Tensor.index_copy_

    def counting_index_copy(tensor, dim, index, source):
        calls.append(index.numel())
        return original(tensor, dim, index, source)

    monkeypatch.setattr(torch.Tensor, "index_copy_", counting_index_copy)
    result = cache.update_compressed_states(states, 0, counts, 1, group_size)
    assert result.shape == (1, page_count * page_size, dim)
    assert len(calls) <= 8, f"compressed merge issued {len(calls)} index_copy_ calls for {page_count} pages"
