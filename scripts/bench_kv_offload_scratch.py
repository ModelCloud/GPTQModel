#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure compressed-cache and offload clone transient scratch.

The legacy arms reproduce the padded dense cache, padded page-merge buffer and
chained clone path that this change replaces.  Peak deltas come from
``torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()`` around one
call; latency uses the interleaved ``bench_ab`` protocol.

Run from the repository root:

    python -m scripts.bench_kv_offload_scratch --device cuda:0
"""

from __future__ import annotations

import argparse
import gc

import torch

from gptqmodel.utils.offload import _clone_into_parameter
from gptqmodel_torch.compressed_cache import (
    CompressedCacheMixin,
    _CompressedPage,
    update_dense_compressed_states,
)
from scripts.bench_ab import ab


_MIB = 1024 * 1024


def legacy_update_dense_compressed_states(previous, states, counts, query_length, group_size):
    starts = counts[:, -query_length - 1].long() // group_size
    capacity = (counts.size(1) + group_size - 2) // group_size
    history = states.new_zeros(states.size(0), capacity + states.size(1), states.size(2))
    if previous is not None:
        history[:, : previous.size(1)] = previous
    slots = starts[:, None] + torch.arange(states.size(1), device=states.device)
    history.scatter_(1, slots[..., None].expand_as(states), states)
    return history[:, :capacity].contiguous()


class _LegacyMerge(CompressedCacheMixin):
    def update_compressed_states(
        self, states, layer_idx, attention_mask, query_length, group_size=1, name="indexer", tail=None, groups=None
    ):
        stream = ("compressed", layer_idx, name)
        past_groups = attention_mask[:, -query_length - 1].long() // group_size
        candidates = states.size(1)
        page_span = (self.page_size + group_size - 1) // group_size
        capacity = (attention_mask.size(1) - 1 + group_size - 1) // group_size
        initialized = any(stream in page.layers for req in self.requests for page in req.pages)
        capacity = max(capacity, candidates) if initialized else candidates
        write_offsets = torch.arange(candidates, device=states.device)
        histories = []
        for req, first, values in zip(self.requests, past_groups, states):
            page = req.pages[-1]
            record = page.layers.get(stream)
            width = page_span + candidates
            if record is None:
                record = _CompressedPage(
                    first.clone(), first.clone(), values.new_zeros((width, *values.shape[1:]))
                )
                page.layers[stream] = record
            elif width > record.values.size(0):
                missing = width - record.values.size(0)
                record.values = torch.cat(
                    (record.values, values.new_zeros((missing, *values.shape[1:])))
                )
            if candidates:
                record.values.index_copy_(0, first - record.first_group + write_offsets, values)
                record.end_group = torch.maximum(record.end_group, first + candidates)
            histories.append([p.layers[stream] for p in req.pages if stream in p.layers])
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
            final_keys = torch.where(
                is_last & (sorted_keys < capacity), sorted_keys, capacity + positions[order]
            )
            buffer = states.new_zeros((capacity + total, *tail_shape))
            buffer.index_copy_(0, final_keys, values[order])
            row.copy_(buffer[:capacity])
        return merged


def _legacy_clone(t, device, dtype, requires_grad):
    target = t
    if dtype is not None and target.dtype != dtype:
        target = target.to(dtype)
    if target.device != device:
        target = target.to(device, non_blocking=False)
    return torch.nn.Parameter(target.detach().clone(), requires_grad=requires_grad)


def _measure_peak(device, fn, *, hold):
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    if hold is not None:
        hold.append(result)
    return peak - baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0)

    # Dense compressed stream: 8192 groups x 512 bf16 = 16 MiB result.
    group_size = 4
    length = 32768
    dim = 512
    counts = torch.arange(length + 1, device=device).expand(2, -1).contiguous()
    capacity = (counts.size(1) + group_size - 2) // group_size
    previous = torch.randn(2, capacity, dim, device=device, dtype=torch.bfloat16)
    states = torch.randn(2, 1, dim, device=device, dtype=torch.bfloat16)
    def legacy_dense():
        return legacy_update_dense_compressed_states(previous, states, counts, 1, group_size)

    def current_dense():
        return update_dense_compressed_states(previous, states, counts, 1, group_size)

    assert torch.equal(legacy_dense(), current_dense())
    old_peak = _measure_peak(device, legacy_dense, hold=None)
    new_peak = _measure_peak(device, current_dense, hold=None)
    dense_latency = ab(
        legacy_dense, current_dense, rounds=args.rounds, iters=args.iters, sync=lambda: torch.cuda.synchronize(device)
    )
    result_bytes = capacity * 2 * dim * 2
    print(
        f"dense: result={result_bytes / _MIB:.2f} MiB peak {old_peak / _MIB:.2f} -> "
        f"{new_peak / _MIB:.2f} MiB latency {dense_latency.baseline.median:.4f} -> "
        f"{dense_latency.candidate.median:.4f} ms ({dense_latency.verdict()})"
    )

    # Page merge: 512 pages x 16 rows x 512 bf16 = 8 MiB merged result.
    page_size, page_count = 16, 512
    sequence = page_size * page_count
    stream = ("compressed", 0, "indexer")

    # Use the dispatch request/page objects directly.
    from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request

    def make_cache():
        torch.manual_seed(77)
        req = _Request([], 1, frozenset(), pages=[_Page() for _ in range(page_count)], position=sequence)
        for page_index, page in enumerate(req.pages):
            first = torch.tensor(page_index * page_size, device=device)
            page.layers[stream] = _CompressedPage(
                first, first + page_size, torch.randn(page_size, dim, device=device, dtype=torch.bfloat16)
            )
        return _BatchCache([req], page_size, layer_count=1)

    legacy_cache = make_cache()
    current_cache = make_cache()
    legacy_merge = _LegacyMerge()
    legacy_merge.requests = legacy_cache.requests
    legacy_merge.page_size = legacy_cache.page_size
    counts_merge = torch.arange(sequence + 1, device=device).expand(1, -1).contiguous()
    states_merge = torch.randn(1, 1, dim, device=device, dtype=torch.bfloat16)
    def legacy_merge_fn():
        return legacy_merge.update_compressed_states(
            states_merge, 0, counts_merge, 1, 1, "indexer"
        )

    def current_merge_fn():
        return current_cache.update_compressed_states(
            states_merge, 0, counts_merge, 1, 1, "indexer"
        )

    assert torch.equal(legacy_merge_fn(), current_merge_fn())
    old_peak = _measure_peak(device, legacy_merge_fn, hold=None)
    new_peak = _measure_peak(device, current_merge_fn, hold=None)
    merge_latency = ab(
        legacy_merge_fn, current_merge_fn, rounds=args.rounds, iters=args.iters, sync=lambda: torch.cuda.synchronize(device)
    )
    result_bytes = sequence * dim * 2
    print(
        f"merge: result={result_bytes / _MIB:.2f} MiB peak {old_peak / _MIB:.2f} -> "
        f"{new_peak / _MIB:.2f} MiB latency {merge_latency.baseline.median:.4f} -> "
        f"{merge_latency.candidate.median:.4f} ms ({merge_latency.verdict()})"
    )

    # Offload clone: CPU FP16 32 MiB -> CUDA FP32 64 MiB result.
    source = torch.randn(4096, 4096, dtype=torch.float16)
    def legacy_clone():
        return _legacy_clone(source, device, torch.float32, False)

    def current_clone():
        return _clone_into_parameter(
            source, device=device, dtype=torch.float32, requires_grad=False
        )

    old_peak = _measure_peak(device, legacy_clone, hold=None)
    new_peak = _measure_peak(device, current_clone, hold=None)
    clone_latency = ab(
        legacy_clone, current_clone, rounds=args.rounds, iters=args.iters, sync=lambda: torch.cuda.synchronize(device)
    )
    print(
        f"clone: result=64.00 MiB peak {old_peak / _MIB:.2f} -> {new_peak / _MIB:.2f}"
        f" MiB latency {clone_latency.baseline.median:.4f} -> "
        f"{clone_latency.candidate.median:.4f} ms ({clone_latency.verdict()})"
    )


if __name__ == "__main__":
    main()
