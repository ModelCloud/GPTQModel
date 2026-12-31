#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure paged-stream and compressed-cache merge transient scratch.

The legacy arms reproduce the per-request cat plus stack read path and the
concatenated-values plus gather page merge.  The candidate arms call the
shipped implementations.  Peak deltas come from
``torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()`` around
one call; latency uses the interleaved ``bench_ab`` protocol.

Run from the repository root:

    python -m scripts.bench_paged_cache_scratch --device cuda:0
"""

from __future__ import annotations

import argparse
import gc
from functools import partial

import torch

from gptqmodel_torch.compressed_cache import _CompressedPage
from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request
from gptqmodel_torch.paged_stream import read_stream
from scripts.bench_ab import ab


_MIB = 1024 * 1024


def legacy_read_stream(cache, name):
    rows = []
    for request in cache.requests:
        pieces = [page.layers[name] for page in request.pages if name in page.layers]
        if not pieces:
            return None
        rows.append(torch.cat(pieces, dim=0))
    return torch.stack(rows)


def legacy_update_compressed_states(
    cache, states, layer_idx, attention_mask, query_length, group_size=1, name="indexer", tail=None
):
    stream = ("compressed", layer_idx, name)
    past_groups = attention_mask[:, -query_length - 1].long() // group_size
    candidates = states.size(1)
    page_span = (cache.page_size + group_size - 1) // group_size
    capacity = (attention_mask.size(1) - 1 + group_size - 1) // group_size
    initialized = any(stream in page.layers for req in cache.requests for page in req.pages)
    capacity = max(capacity, candidates) if initialized else candidates
    write_offsets = torch.arange(candidates, device=states.device)
    histories = []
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
        histories.append([p.layers[stream] for p in req.pages if stream in p.layers])

    if tail is not None:
        cache._write_state(("compression_tail", layer_idx, name), tail)

    tail_shape = states.shape[2:]
    device = states.device
    merged = states.new_zeros((len(histories), capacity, *tail_shape))
    for row, history in zip(merged, histories):
        if not history:
            continue
        widths = [entry.values.size(0) for entry in history]
        total = sum(widths)
        firsts = torch.stack([entry.first_group for entry in history]).to(device=device)
        ends = torch.stack([entry.end_group for entry in history]).to(device=device)
        width_tensor = torch.tensor(widths, dtype=torch.long, device=device)
        offsets = torch.cumsum(width_tensor, 0) - width_tensor
        positions = torch.arange(total, device=device)
        local = positions - torch.repeat_interleave(offsets, width_tensor)
        indices = torch.repeat_interleave(firsts, width_tensor) + local
        live_ends = torch.repeat_interleave(ends, width_tensor)
        values = torch.cat([entry.values for entry in history], dim=0)
        live = (indices < live_ends) & (indices < capacity)
        keys = torch.where(live, indices, capacity + positions)
        sorted_keys, order = torch.sort(keys, stable=True)
        is_last = torch.ones_like(sorted_keys, dtype=torch.bool)
        if total > 1:
            is_last[:-1] = sorted_keys[:-1] != sorted_keys[1:]
        keep = is_last & (sorted_keys < capacity)
        row.index_copy_(0, sorted_keys[keep], values[order[keep]])
    return merged


def _measure_peak(device, fn):
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    del result
    return peak


def _make_stream_cache(device, batch, page_size, pages, dim, dtype=torch.bfloat16):
    torch.manual_seed(11)
    requests = []
    for _ in range(batch):
        request = _Request([], 1, frozenset(), pages=[_Page() for _ in range(pages)], position=pages * page_size)
        for page in request.pages:
            page.layers[("k",)] = torch.randn(page_size, dim, device=device, dtype=dtype)
        requests.append(request)
    return _BatchCache(requests, page_size, layer_count=1)


def _make_page_cache(device, batch, page_size, pages, dim, dtype=torch.bfloat16):
    torch.manual_seed(29)
    stream = ("compressed", 0, "indexer")
    requests = []
    for _ in range(batch):
        request = _Request([], 1, frozenset(), pages=[_Page() for _ in range(pages)], position=pages * page_size)
        for page_index, page in enumerate(request.pages):
            first = torch.tensor(page_index * page_size, device=device)
            page.layers[stream] = _CompressedPage(
                first, first + page_size, torch.randn(page_size, dim, device=device, dtype=dtype)
            )
        requests.append(request)
    return _BatchCache(requests, page_size, layer_count=1)


def _make_prefill_cache(device, candidates, page_size, dim, dtype=torch.bfloat16):
    torch.manual_seed(31)
    stream = ("compressed", 0, "indexer")
    request = _Request([], 1, frozenset(), pages=[_Page()], position=0)
    page = request.pages[0]
    page_span = (page_size + 1 - 1) // 1
    page.layers[stream] = _CompressedPage(
        torch.tensor(0, device=device),
        torch.tensor(0, device=device),
        torch.zeros(page_span + candidates, dim, device=device, dtype=dtype),
    )
    cache = _BatchCache([request], page_size, layer_count=1)
    counts = torch.arange(candidates + 1, device=device).expand(1, -1).contiguous()
    states = torch.randn(1, candidates, dim, device=device, dtype=dtype)
    return cache, states, counts, candidates


def _report(label, old_peak, new_peak, result_bytes, result):
    print(
        f"{label}: result={result_bytes / _MIB:.2f} MiB peak {old_peak / _MIB:.2f} -> "
        f"{new_peak / _MIB:.2f} MiB latency {result.baseline.median:.4f} -> "
        f"{result.candidate.median:.4f} ms ({result.verdict()}, noise {result.noise_floor * 100:.1f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--only", default="", help="run only labels containing this text")
    args = parser.parse_args()
    device = torch.device(args.device)
    sync = partial(torch.cuda.synchronize, device)

    # Paged stream reads: decode (long page list) and prefill (large batch).
    for label, batch, page_size, pages, dim in (
        ("stream decode B4 S8192 D576", 4, 16, 512, 576),
        ("stream decode B1 S8192 D1024", 1, 16, 512, 1024),
        ("stream prefill B8 S4096 D512", 8, 16, 256, 512),
    ):
        if args.only and args.only not in label:
            continue
        cache = _make_stream_cache(device, batch, page_size, pages, dim)
        name = ("k",)
        old = partial(legacy_read_stream, cache, name)
        new = partial(read_stream, cache, name)
        assert torch.equal(old(), new())
        old_peak = _measure_peak(device, old)
        new_peak = _measure_peak(device, new)
        result = ab(old, new, rounds=args.rounds, iters=args.iters, sync=sync)
        result_bytes = batch * pages * page_size * dim * 2
        _report(label, old_peak, new_peak, result_bytes, result)

    # Page merge decode: 512 pages of 16 groups each.
    for label, batch, page_size, pages, dim in (
        ("merge decode B1 G8192 D512", 1, 16, 512, 512),
        ("merge decode B4 G4096 D512", 4, 16, 256, 512),
    ):
        if args.only and args.only not in label:
            continue
        caches = []
        for _ in range(2):
            caches.append(_make_page_cache(device, batch, page_size, pages, dim))
        sequence = page_size * pages
        counts = torch.arange(sequence + 1, device=device).expand(batch, -1).contiguous()
        states = torch.randn(batch, 1, dim, device=device, dtype=torch.bfloat16)
        old_cache, new_cache = caches
        old = partial(legacy_update_compressed_states, old_cache, states, 0, counts, 1, 1)
        new = partial(new_cache.update_compressed_states, states, 0, counts, 1, 1)
        assert torch.equal(old(), new())
        old_peak = _measure_peak(device, old)
        new_peak = _measure_peak(device, new)
        result = ab(old, new, rounds=args.rounds, iters=args.iters, sync=sync)
        result_bytes = batch * sequence * dim * 2
        _report(label, old_peak, new_peak, result_bytes, result)

    # Page merge prefill: one page record holds the whole candidate chunk.
    for label, candidates, dim in (
        ("merge prefill G4096 D512", 4096, 512),
        ("merge prefill G8192 D1024", 8192, 1024),
    ):
        if args.only and args.only not in label:
            continue
        old_cache, old_states, old_counts, _ = _make_prefill_cache(device, candidates, 16, dim)
        new_cache, new_states, new_counts, _ = _make_prefill_cache(device, candidates, 16, dim)
        old = partial(
            legacy_update_compressed_states, old_cache, old_states, 0, old_counts, candidates, 1
        )
        new = partial(
            new_cache.update_compressed_states, new_states, 0, new_counts, candidates, 1
        )
        assert torch.equal(old(), new())
        old_peak = _measure_peak(device, old)
        new_peak = _measure_peak(device, new)
        result = ab(old, new, rounds=args.rounds, iters=args.iters, sync=sync)
        result_bytes = candidates * dim * 2
        _report(label, old_peak, new_peak, result_bytes, result)


if __name__ == "__main__":
    main()
